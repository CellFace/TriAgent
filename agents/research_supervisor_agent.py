import asyncio
import uuid
import boto3
from botocore.exceptions import ClientError
from typing import Dict, Any, List, Optional, Literal
import json
from typing_extensions import TypedDict
import re # Added for new_code

from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, BaseMessage, ToolMessage
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from .base_agent import BaseAgent, AgentConfig
try:
    from ..core.configuration import load_configuration
    from ..core.prompts import topic_planning_prompt
    from .research_sub_agent import ResearchSubAgent
    from ..graph.state import ResearchSupervisorState, TopicPlan, ResearchFinding
    from ..core import research_supervisor_system_prompt, topic_planning_prompt, get_today_str, get_timestamp, think_tool
    from ..graph.state import ConductResearch, ResearchComplete
    from ..utils.llm_config import get_llm, list_models
except ImportError:
    from core.configuration import load_configuration
    from core.prompts import topic_planning_prompt
    from agents.research_sub_agent import ResearchSubAgent
    from graph.state import ResearchSupervisorState, TopicPlan, ResearchFinding
    from core import research_supervisor_system_prompt, topic_planning_prompt, get_today_str, get_timestamp, think_tool
    from graph.state import ConductResearch, ResearchComplete
    from utils.llm_config import get_llm, list_models

# Unified LLM access (Bedrock/OpenAI) via structured config


class ResearchTopic(BaseModel):
    """Research topic definition."""
    topic_id: str = Field(description="Unique identifier for the topic")
    topic_name: str = Field(description="Name of the research topic")
    topic_description: str = Field(description="Detailed description of the topic")
    research_questions: List[str] = Field(description="Specific research questions")
    expected_outcomes: List[str] = Field(description="Expected outcomes from research")
    priority: int = Field(description="Priority level (1=highest, 5=lowest)")
    estimated_complexity: str = Field(description="Estimated complexity (low/medium/high)")


class ResearchStrategy(BaseModel):
    """Research strategy and coordination plan."""
    total_topics: int = Field(description="Total number of research topics")
    parallel_execution: bool = Field(description="Whether topics can be researched in parallel")
    estimated_duration: str = Field(description="Estimated research duration")
    resource_requirements: List[str] = Field(description="Required resources for research")
    quality_thresholds: Dict[str, float] = Field(description="Quality thresholds for findings")


class ResearchSupervisorAgent(BaseAgent):
    """
    Research Supervisor Agent for coordinating research activities using LangGraph.
    
    This agent implements the supervisor pattern where:
    1. A supervisor agent coordinates research activities and delegates tasks
    2. Multiple researcher agents work on specific sub-topics independently
    3. Results are aggregated and compressed for final reporting
    4. The supervisor uses parallel research execution to improve efficiency
    
    The supervisor uses parallel research execution to improve efficiency while
    maintaining isolated context windows for each research topic.
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the research supervisor agent."""
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.research_model,  # Default sourced from centralized config
            temperature=cfg.research_temperature,  # Lower temperature for more consistent output
            system_prompt=research_supervisor_system_prompt,
            tools=[ConductResearch, ResearchComplete, think_tool],
            memory_enabled=True,
            output_dir="data/output"
        )
        
        if config:
            # Merge with default config
            for key, value in config.items():
                if key in default_config:
                    default_config[key] = value
        
        super().__init__("research_supervisor_agent", default_config)
        
        # Research coordination state
        self.active_sub_agents: Dict[str, ResearchSubAgent] = {}
        self.completed_topics: List[str] = []
        self.research_findings: List[Dict[str, Any]] = []
        self.evidence_store: List[Dict[str, Any]] = []
        # Cross-subagent URL history to reduce overlap
        self.global_seen_urls: set = set()
        
        # Configuration (centralized)
        self.configuration = load_configuration()
        self.max_concurrent_agents = self.configuration.max_concurrent_research_units
        self.max_research_iterations = self.configuration.max_researcher_iterations
        
        # Initialize LangGraph components
        self._initialize_langgraph()
        
        self.logger.info("Research Supervisor Agent initialized with LangGraph support")
    
    def _initialize_langgraph(self):
        """Initialize the LangGraph supervisor workflow using structured LLM config."""
        # Use BaseAgent-initialized model (from config.yaml). No hardcoded model names here.
        self.default_model = load_configuration().research_model
        
        # Build supervisor graph
        supervisor_builder = StateGraph(ResearchSupervisorState)
        supervisor_builder.add_node("supervisor", self._supervisor_node)
        supervisor_builder.add_node("supervisor_tools", self._supervisor_tools_node)
        supervisor_builder.add_edge(START, "supervisor")
        supervisor_builder.add_edge("supervisor", "supervisor_tools")
        
        # Add conditional edge from supervisor_tools
        def should_continue(state: ResearchSupervisorState) -> str:
            """Route based on whether we should continue or end."""
            # Check if we have a ResearchComplete tool call
            supervisor_messages = state.get("supervisor_messages", [])
            if not supervisor_messages:
                return "__end__"
            
            most_recent_message = supervisor_messages[-1]
            if hasattr(most_recent_message, 'tool_calls') and most_recent_message.tool_calls:
                research_complete = any(
                    tool_call["name"] == "ResearchComplete" 
                    for tool_call in most_recent_message.tool_calls
                )
                if research_complete:
                    return "__end__"
            
            # Check iteration limit
            research_iterations = state.get("research_iterations", 0)
            if research_iterations >= self.max_research_iterations:
                return "__end__"
            
            return "supervisor"
        
        supervisor_builder.add_conditional_edges(
            "supervisor_tools",
            should_continue,
            {
                "supervisor": "supervisor",
                "__end__": "__end__"
            }
        )
        
        self.supervisor_agent = supervisor_builder.compile()
    
    @property
    def workflow(self):
        """Property to access the LangGraph workflow."""
        return self.supervisor_agent
    
    def _invoke_bedrock_model(self, messages: List[BaseMessage], model_id: str = None) -> str:
        """Invoke the configured LLM (driven by config.yaml via BaseAgent)."""
        try:
            model = getattr(self, "model_with_tools", None) or getattr(self, "model", None)
            if model is None:
                raise RuntimeError("Model is not initialized")
            response = model.invoke(messages)
            return getattr(response, "content", str(response))
        except Exception as e:
            self.logger.error(f"Error invoking configured LLM: {e}")
            raise
    
    # Mock response removed per requirement: do not synthesize outputs when model is unavailable.
    
    async def _supervisor_node(self, state: ResearchSupervisorState) -> Command[Literal["supervisor_tools"]]:
        """Coordinate research activities using tool-bound LLM.

        Analyzes the research brief and current progress to decide:
        - What research topics need investigation
        - Whether to conduct parallel research
        - When research is complete

        Args:
            state: Current supervisor state with messages and research progress

        Returns:
            Command to proceed to supervisor_tools node with updated state
        """
        supervisor_messages = state.get("supervisor_messages", [])

        # Prepare system message with current date and constraints
        system_message = research_supervisor_system_prompt.format(
            date=get_today_str(), 
            max_concurrent_research_units=self.max_concurrent_agents,
            max_researcher_iterations=self.max_research_iterations
        )
        
        # Add research context
        brief_1 = state.get("brief_1", {})
        brief_2 = state.get("brief_2", "")
        research_brief = state.get("research_brief", "")
        
        # Create context message with truncated content
        brief_1_text = brief_1.get('research_brief', brief_1.get('clarified_problem_statement', 'Not provided'))
        if len(brief_1_text) > 1000:  # Increased from 200 to 1000
            brief_1_text = brief_1_text[:1000] + "..."
        
        # brief_2 is now a string, not a dictionary
        brief_2_text = brief_2 if isinstance(brief_2, str) else 'Not provided'
        if len(brief_2_text) > 1000:  # Increased from 200 to 1000
            brief_2_text = brief_2_text[:1000] + "..."
        
        research_brief_text = research_brief
        if len(research_brief_text) > 300:
            research_brief_text = research_brief_text[:300] + "..."
        
        planning_instructions = topic_planning_prompt.format(max_topics=self.max_concurrent_agents)
        context_message = f"""
Research Context:
BRIEF-1 (Research context provided by the user for the research):
{brief_1_text}

BRIEF-2 (Biomarkers found by the data analysis tool for validation of the user's research query in the literature):
{brief_2_text}

{planning_instructions}
"""
        
        # Create proper message structure (LLM will propose topics via tool calls)
        messages = [SystemMessage(content=system_message)]
        
        # Add context as a human message only on first iteration to avoid breaking tool_use -> tool_result adjacency
        if context_message.strip() and not supervisor_messages:
            messages.append(HumanMessage(content=context_message))
        
        # Add any existing supervisor messages in order to preserve tool_use -> tool_result adjacency
        if supervisor_messages:
            messages.extend(supervisor_messages)

        # Do not hardcode additional guidance here; rely on prompts from core.prompts

        # Use tool-bound model directly (like Open Deep Research)
        # This ensures proper tool call extraction by LangChain
        if self.model_with_tools is None:
            raise RuntimeError("Model with tools is not initialized")
        
        response = await self.model_with_tools.ainvoke(messages)
        
        # Debug: Log what the LLM actually returned
        print(f"DEBUG: LLM Response Type: {type(response)}")
        print(f"DEBUG: LLM Response Content: {getattr(response, 'content', 'No content')}")
        print(f"DEBUG: LLM Tool Calls: {getattr(response, 'tool_calls', 'No tool_calls attribute')}")
        if hasattr(response, 'tool_calls') and response.tool_calls:
            print(f"DEBUG: Number of tool calls: {len(response.tool_calls)}")
            for i, tool_call in enumerate(response.tool_calls):
                print(f"DEBUG: Tool call {i}: {tool_call}")
        else:
            print("DEBUG: No tool calls found!")

        print(f"DEBUG: _supervisor_node updating state with {len([response])} messages")
        print(f"DEBUG: Current research_iterations: {state.get('research_iterations', 0)}")
        # Ensure topics_plan exists up front for robust supervision
        planned_topics = state.get("topics_plan", []) or []
        try:
            if not planned_topics:
                topics_models = await self.generate_research_topics(brief_1=brief_1, brief_2=brief_2)
                # Convert Pydantic models to plain dicts
                planned_topics = [t.dict() if hasattr(t, 'dict') else dict(t) for t in (topics_models or [])]
        except Exception as _e:
            # Leave planned_topics as-is on failure
            pass

        return Command(
            goto="supervisor_tools",
            update={
                "supervisor_messages": [response],
                "research_iterations": state.get("research_iterations", 0) + 1,
                "topics_plan": planned_topics,
            }
        )
    
    # Manual parsing methods removed - now using LangChain native tool calling

    async def _supervisor_tools_node(self, state: ResearchSupervisorState) -> Dict[str, Any]:
        """Execute supervisor decisions - either conduct research or end the process.

        Handles:
        - Executing think_tool calls for strategic reflection
        - Launching parallel research agents for different topics
        - Aggregating research results
        - Determining when research is complete

        Args:
            state: Current supervisor state with messages and iteration count

        Returns:
            Command to continue supervision, end process, or handle errors
        """
        print("DEBUG: _supervisor_tools_node called")
        supervisor_messages = state.get("supervisor_messages", [])
        research_iterations = state.get("research_iterations", 0)
        print(f"DEBUG: supervisor_messages count: {len(supervisor_messages)}")
        print(f"DEBUG: research_iterations: {research_iterations}")
        
        if not supervisor_messages:
            print("DEBUG: No supervisor messages, ending")
            return {
                "notes": [],
                "research_brief": state.get("research_brief", "")
            }
        most_recent_message = supervisor_messages[-1]

        # Initialize variables for single return pattern
        tool_messages = []
        intervention_messages: List[BaseMessage] = []  # guidance messages to drive tool-call compliance
        had_real_tool_calls = False  # Whether we are responding to actual LLM-declared tool calls
        all_raw_notes = []
        next_step = "supervisor"  # Default next step
        should_end = False

        # Debug: Log the most recent message
        print(f"DEBUG: Most recent message type: {type(most_recent_message)}")
        print(f"DEBUG: Has tool_calls attribute: {hasattr(most_recent_message, 'tool_calls')}")
        if hasattr(most_recent_message, 'tool_calls'):
            print(f"DEBUG: Tool calls: {most_recent_message.tool_calls}")
        
        # Check exit criteria first
        exceeded_iterations = research_iterations >= self.max_research_iterations
        no_tool_calls = not hasattr(most_recent_message, 'tool_calls') or not most_recent_message.tool_calls
        research_complete = False
        
        # Check if only think_tool is being called (infinite loop detection)
        only_think_tool = False
        if not no_tool_calls:
            research_complete = any(
                tool_call["name"] == "ResearchComplete" 
                for tool_call in most_recent_message.tool_calls
            )
            # Check if only think_tool is being called
            only_think_tool = all(
                tool_call["name"] == "think_tool" 
                for tool_call in most_recent_message.tool_calls
            )
        
        print(f"DEBUG: Exit criteria - exceeded_iterations: {exceeded_iterations}, no_tool_calls: {no_tool_calls}, research_complete: {research_complete}, only_think_tool: {only_think_tool}")
        
        # Gate ResearchComplete: require at least one topic (proxy for ≥1 ConductResearch run)
        if research_complete:
            topics_plan = state.get("topics_plan", []) or []
            has_min_topics = isinstance(topics_plan, list) and len(topics_plan) >= 1
            if not has_min_topics:
                print("DEBUG: ResearchComplete blocked: no topics generated and no sub-agent research executed yet")
                # Send a tool observation back instructing the model to generate topics and run ConductResearch
                for tool_call in most_recent_message.tool_calls:
                    if tool_call["name"] == "ResearchComplete":
                        gate_msg = (
                            f"Cannot complete: no topics generated. Generate exactly {self.max_concurrent_agents} topics "
                            "and call ConductResearch for each (or at least one) before completing."
                        )
                        tool_messages.append(
                            ToolMessage(
                                content=gate_msg,
                                tool_call_id=tool_call["id"],
                            )
                        )
                        # Persist attempted completion summary for artifact visibility
                        try:
                            state["research_complete_attempt"] = {
                                "tool_call_id": tool_call.get("id"),
                                "completion_summary": tool_call.get("args", {}).get("completion_summary", ""),
                                "blocked": True,
                                "reason": "no topics generated and no sub-agent research executed yet",
                            }
                        except Exception:
                            pass
                # Do NOT end; continue processing other tool calls (e.g., ConductResearch) below
            else:
                print("DEBUG: ResearchComplete tool called, ending workflow")
                should_end = True
                next_step = "__end__"
                
                # Create ToolMessage to close out the ResearchComplete call
                tool_messages = []
                final_summary_text = ""
                for tool_call in most_recent_message.tool_calls:
                    if tool_call["name"] == "ResearchComplete":
                        tool_result = tool_call["args"].get("completion_summary", "Research completed successfully.")
                        tool_message = ToolMessage(
                            content=tool_result,
                            tool_call_id=tool_call["id"]
                        )
                        tool_messages.append(tool_message)
                        final_summary_text = tool_result
                if final_summary_text:
                    state["final_summary"] = final_summary_text
                
                # Combine existing messages with tool messages for proper validation
                all_messages = supervisor_messages + tool_messages
                # Build tool trace and serialized messages
                tool_trace = []
                try:
                    for tm in tool_messages:
                        tool_trace.append({
                            "type": getattr(tm, "name", "tool"),
                            "tool_call_id": getattr(tm, "tool_call_id", None),
                            "content": getattr(tm, "content", ""),
                        })
                except Exception:
                    pass
                messages_serialized = []
                try:
                    for m in all_messages:
                        if isinstance(m, ToolMessage):
                            messages_serialized.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
                        elif isinstance(m, AIMessage):
                            messages_serialized.append({"role": "ai", "content": m.content, "tool_calls": getattr(m, "tool_calls", [])})
                        elif isinstance(m, HumanMessage):
                            messages_serialized.append({"role": "human", "content": m.content})
                        elif isinstance(m, SystemMessage):
                            messages_serialized.append({"role": "system", "content": m.content})
                        else:
                            messages_serialized.append({"role": "other", "content": getattr(m, "content", "")})
                except Exception:
                    pass
                return {
                    "supervisor_messages": all_messages,
                    "notes": self._get_notes_from_tool_calls(all_messages),
                    "research_brief": state.get("research_brief", ""),
                    "tool_trace": tool_trace,
                    "final_summary": state.get("final_summary", ""),
                    "supervisor_messages_serialized": messages_serialized,
                }
        
        # Force end if only think_tool is being called repeatedly
        if only_think_tool and research_iterations > 1:
            print("DEBUG: Detected infinite think_tool loop, forcing end")
            should_end = True
            next_step = "__end__"
            
            # Create ToolMessage to close out the pending think_tool call
            tool_messages = []
            for tool_call in most_recent_message.tool_calls:
                tool_result = f"Research completed after {research_iterations} iterations. Ending workflow to prevent infinite loop."
                tool_message = ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call["id"]
                )
                tool_messages.append(tool_message)
            
            # Combine existing messages with tool messages for proper validation
            all_messages = supervisor_messages + tool_messages
            return {
                "supervisor_messages": all_messages,
                "notes": self._get_notes_from_tool_calls(all_messages),
                "research_brief": state.get("research_brief", "")
            }
        
        # Do NOT fabricate tool results. We only end early on think_tool loops.

        # If we've exceeded iterations, end regardless (emit synthetic completion summary)
        if exceeded_iterations:
            should_end = True
            next_step = "__end__"
            try:
                planned_names = ", ".join([str(t.get("topic_name", t.get("topic_id", ""))) for t in (state.get("topics_plan") or [])])
            except Exception:
                planned_names = ""
            final_summary_text = (
                f"Research concluded due to reaching iteration limit ({research_iterations}). "
                f"Completed topics: {len(state.get('completed_topics', []))}. "
                f"Topics planned: {planned_names}"
            )
            state["final_summary"] = final_summary_text
            # Do not emit synthetic ToolMessage here; summary will be included in state/tool_trace only

        # If there are no tool calls but we already have topics, proactively run sub-agents for pending topics
        elif no_tool_calls:
            topics_plan = state.get("topics_plan", []) or []
            # Do not emit synthetic ToolMessages; rely on guidance HumanMessage below

            # Attempt to parse topics from the most recent AI message content if provided as JSON/text
            try:
                if not topics_plan and hasattr(most_recent_message, "content"):
                    content = most_recent_message.content
                    if isinstance(content, str) and content.strip():
                        try:
                            parsed = json.loads(content)
                            candidates = []
                            if isinstance(parsed, dict):
                                candidates = parsed.get("topics") or parsed.get("topics_plan") or []
                            elif isinstance(parsed, list):
                                candidates = parsed
                            if isinstance(candidates, list) and candidates:
                                normalized = []
                                for idx, item in enumerate(candidates):
                                    if isinstance(item, str):
                                        name = item.strip()
                                        if not name:
                                            continue
                                        normalized.append({
                                            "topic_id": f"topic_{idx+1}",
                                            "topic_name": name[:200],
                                            "topic_description": f"Research on {name[:180]}",
                                            "research_questions": [f"What are the key aspects of {name[:120]}?"],
                                            "expected_outcomes": [f"Understanding of {name[:120]}"],
                                            "priority": min(idx+1, 5),
                                            "estimated_complexity": "medium",
                                        })
                                    elif isinstance(item, dict):
                                        normalized.append({
                                            "topic_id": str(item.get("topic_id") or item.get("id") or f"topic_{idx+1}"),
                                            "topic_name": item.get("topic_name") or item.get("name") or item.get("title") or f"Research Topic {idx+1}",
                                            "topic_description": item.get("topic_description") or item.get("description") or "Research on the specified topic",
                                            "research_questions": item.get("research_questions") or item.get("questions") or ["What are the key aspects of this topic?"],
                                            "expected_outcomes": item.get("expected_outcomes") or item.get("outcomes") or ["Understanding of the topic area"],
                                            "priority": int(item.get("priority") or 3),
                                            "estimated_complexity": item.get("estimated_complexity") or item.get("complexity") or "medium",
                                        })
                                topics_plan = normalized[: self.max_concurrent_agents]
                                state["topics_plan"] = topics_plan
                                print(f"DEBUG: Parsed {len(topics_plan)} topics from AI content")
                        except Exception:
                            # Non-JSON content; ignore
                            pass
            except Exception as e:
                self.logger.warning(f"Failed to parse topics from AI content: {e}")
            completed_ids = set(str(tid) for tid in state.get("completed_topics", []))
            pending_topics = [t for t in topics_plan if str(t.get("topic_id")) not in completed_ids]

            # Enforce tool-call compliance: instruct model to call ConductResearch, do not run sub-agents programmatically
            pending_names = ", ".join([
                str(t.get("topic_name") or t.get("name") or t.get("topic_description", ""))[:200]
                for t in pending_topics[: self.max_concurrent_agents]
            ])
            guidance = (
                "Please EMIT tool calls now. For each pending topic, call ConductResearch with args: "
                "{\"research_topic\": <topic_name>, \"research_context\": {\"brief_1\": ..., \"brief_2\": ...}}. "
                f"Pending topics: {pending_names}. Do not return prose or JSON; only tool calls."
            )
            try:
                intervention_messages.append(HumanMessage(content=guidance))
            except Exception:
                pass
            # Continue loop and let the LLM issue tool calls next iteration
            should_end = False
            next_step = "supervisor"

        else:
            # Execute ALL tool calls before deciding next step
            try:
                print(f"DEBUG: Processing tool calls: {most_recent_message.tool_calls}")
                # Separate think_tool calls from ConductResearch calls
                think_tool_calls = [
                    tool_call for tool_call in most_recent_message.tool_calls 
                    if tool_call["name"] == "think_tool"
                ]

                conduct_research_calls = [
                    tool_call for tool_call in most_recent_message.tool_calls 
                    if tool_call["name"] == "ConductResearch"
                ]
                
                print(f"DEBUG: Think tool calls: {len(think_tool_calls)}")
                print(f"DEBUG: ConductResearch calls: {len(conduct_research_calls)}")

                # Handle think_tool calls (synchronous)
                for tool_call in think_tool_calls:
                    try:
                        observation = think_tool.invoke(tool_call["args"])
                        tool_messages.append(
                            ToolMessage(
                                content=observation,
                                name=tool_call["name"],
                                tool_call_id=tool_call["id"]
                            )
                        )
                        print(f"DEBUG: Added think_tool result: {tool_call['id']}")
                    except Exception as e:
                        self.logger.error(f"Error executing think_tool: {e}")
                        tool_messages.append(
                            ToolMessage(
                                content=f"Error in think_tool: {str(e)}",
                                name=tool_call["name"],
                                tool_call_id=tool_call["id"]
                            )
                        )
                        print(f"DEBUG: Added think_tool error result: {tool_call['id']}")

                # Handle ConductResearch calls (asynchronous) with concurrency limit
                if conduct_research_calls:
                    # Enforce concurrency limit similar to open_deep_research
                    allowed = conduct_research_calls[: self.max_concurrent_agents]
                    overflow = conduct_research_calls[self.max_concurrent_agents :]

                    # Launch parallel research agents only for allowed calls
                    coros = [
                        self._execute_research_topic(tool_call["args"]) for tool_call in allowed
                    ]

                    tool_results = await asyncio.gather(*coros)

                    # Convert successful observations to ToolMessages
                    for result, tool_call in zip(tool_results, allowed):
                        tool_messages.append(
                            ToolMessage(
                                content=result.get("compressed_research", "Error synthesizing research report"),
                                name=tool_call["name"],
                                tool_call_id=tool_call["id"],
                            )
                        )

                    # Persist topics into state.topics_plan when ConductResearch is observed
                    # Create minimal structured topics if none exist
                    existing_topics = state.get("topics_plan", []) or []
                    new_topics = []
                    for tool_call in allowed:
                        topic_name = tool_call.get("args", {}).get("research_topic")
                        if isinstance(topic_name, str) and topic_name.strip():
                            new_topics.append({
                                "topic_id": f"topic_{len(existing_topics) + len(new_topics) + 1}",
                                "topic_name": topic_name.strip(),
                                "topic_description": topic_name.strip(),
                                "research_questions": [],
                                "expected_outcomes": [],
                                "priority": 3,
                                "estimated_complexity": "medium",
                            })
                    state["topics_plan"] = existing_topics + new_topics

                    # Add overflow notices
                    for overflow_call in overflow:
                        tool_messages.append(
                            ToolMessage(
                                content=(
                                    f"Error: Exceeded maximum concurrent research units ({self.max_concurrent_agents}). "
                                    "Please reduce the number of ConductResearch calls."
                                ),
                                name=overflow_call["name"],
                                tool_call_id=overflow_call["id"],
                            )
                        )

                    # Aggregate raw notes from all research
                    all_raw_notes = [
                        "\n".join(result.get("raw_notes", [])) for result in tool_results
                    ]

                    # Mark newly added topics as completed
                    completed_ids = set(str(tid) for tid in state.get("completed_topics", []))
                    for nt in new_topics:
                        tid = str(nt.get("topic_id"))
                        if tid:
                            completed_ids.add(tid)
                    state["completed_topics"] = list(completed_ids)

                    # Do not emit synthetic think_tool ToolMessages; assessment may be logged elsewhere if needed

                    # Continue supervision to allow further planning/iterations
                    should_end = False
                    next_step = "supervisor"
                # Mark that we processed actual tool calls (even if only think)
                had_real_tool_calls = bool(think_tool_calls or conduct_research_calls)

            except Exception as e:
                self.logger.error(f"Error in supervisor tools: {e}")
                should_end = True
                next_step = "__end__"

        # Single return point with appropriate state updates
        if should_end:
            # Combine existing messages with tool messages for proper validation
            # Ensure tool_results directly follow the AI tool_use message; guidance (if any) comes after
            all_messages = supervisor_messages + (tool_messages if had_real_tool_calls else []) + intervention_messages
            # Expose tool messages for debugging/trace
            tool_trace = []
            try:
                for tm in tool_messages:
                    tool_trace.append({
                        "type": getattr(tm, "name", "tool"),
                        "tool_call_id": getattr(tm, "tool_call_id", None),
                        "content": getattr(tm, "content", ""),
                    })
                if intervention_messages:
                    tool_trace.append({
                        "type": "supervisor_gate",
                        "tool_call_id": None,
                        "content": "Injected guidance to emit ConductResearch calls",
                    })
            except Exception:
                pass
            # Collect AI tool calls snapshot
            ai_tool_calls = []
            try:
                for m in all_messages:
                    if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                        ai_tool_calls.extend(list(getattr(m, "tool_calls", [])))
            except Exception:
                pass
            # Serialize messages for artifact visibility
            messages_serialized = []
            try:
                for m in all_messages:
                    if isinstance(m, ToolMessage):
                        messages_serialized.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
                    elif isinstance(m, AIMessage):
                        messages_serialized.append({"role": "ai", "content": m.content, "tool_calls": getattr(m, "tool_calls", [])})
                    elif isinstance(m, HumanMessage):
                        messages_serialized.append({"role": "human", "content": m.content})
                    elif isinstance(m, SystemMessage):
                        messages_serialized.append({"role": "system", "content": m.content})
                    else:
                        messages_serialized.append({"role": "other", "content": getattr(m, "content", "")})
            except Exception:
                pass
            return {
                # Ensure tool messages are recorded to close out any pending tool_calls
                "supervisor_messages": all_messages,
                # Include any new tool messages when extracting notes
                "notes": self._get_notes_from_tool_calls(supervisor_messages + tool_messages),
                "research_brief": state.get("research_brief", ""),
                "tool_trace": tool_trace,
                "final_summary": state.get("final_summary", ""),
                "supervisor_messages_serialized": messages_serialized,
                "research_complete_attempt": state.get("research_complete_attempt", None),
                "ai_tool_calls": ai_tool_calls,
            }
        else:
            # If no tool messages were produced, avoid infinite loops and end
            if not tool_messages:
                all_messages = supervisor_messages + intervention_messages
                tool_trace = []
                if intervention_messages:
                    tool_trace.append({
                        "type": "supervisor_gate",
                        "tool_call_id": None,
                        "content": "Injected guidance to emit ConductResearch calls",
                    })
                # Serialize messages
                messages_serialized = []
                try:
                    for m in all_messages:
                        if isinstance(m, ToolMessage):
                            messages_serialized.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
                        elif isinstance(m, AIMessage):
                            messages_serialized.append({"role": "ai", "content": m.content, "tool_calls": getattr(m, "tool_calls", [])})
                        elif isinstance(m, HumanMessage):
                            messages_serialized.append({"role": "human", "content": m.content})
                        elif isinstance(m, SystemMessage):
                            messages_serialized.append({"role": "system", "content": m.content})
                        else:
                            messages_serialized.append({"role": "other", "content": getattr(m, "content", "")})
                except Exception:
                    pass
                # Collect AI tool calls snapshot
                ai_tool_calls = []
                try:
                    for m in all_messages:
                        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                            ai_tool_calls.extend(list(getattr(m, "tool_calls", [])))
                except Exception:
                    pass
                return {
                    "supervisor_messages": all_messages,
                    "notes": self._get_notes_from_tool_calls(supervisor_messages),
                    "research_brief": state.get("research_brief", ""),
                    "tool_trace": tool_trace,
                    "supervisor_messages_serialized": messages_serialized,
                    "research_complete_attempt": state.get("research_complete_attempt", None),
                    "ai_tool_calls": ai_tool_calls,
                }
            # Combine existing messages with tool messages for proper validation
            all_messages = supervisor_messages + (tool_messages if had_real_tool_calls else []) + intervention_messages
            tool_trace = []
            try:
                for tm in tool_messages:
                    tool_trace.append({
                        "type": getattr(tm, "name", "tool"),
                        "tool_call_id": getattr(tm, "tool_call_id", None),
                        "content": getattr(tm, "content", ""),
                    })
                if intervention_messages:
                    tool_trace.append({
                        "type": "supervisor_gate",
                        "tool_call_id": None,
                        "content": "Injected guidance to emit ConductResearch calls",
                    })
            except Exception:
                pass
            # Serialize messages
            messages_serialized = []
            try:
                for m in all_messages:
                    if isinstance(m, ToolMessage):
                        messages_serialized.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
                    elif isinstance(m, AIMessage):
                        messages_serialized.append({"role": "ai", "content": m.content, "tool_calls": getattr(m, "tool_calls", [])})
                    elif isinstance(m, HumanMessage):
                        messages_serialized.append({"role": "human", "content": m.content})
                    elif isinstance(m, SystemMessage):
                        messages_serialized.append({"role": "system", "content": m.content})
                    else:
                        messages_serialized.append({"role": "other", "content": getattr(m, "content", "")})
            except Exception:
                pass
            # Collect AI tool calls snapshot
            ai_tool_calls = []
            try:
                for m in all_messages:
                    if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                        ai_tool_calls.extend(list(getattr(m, "tool_calls", [])))
            except Exception:
                pass
            return {
                "supervisor_messages": all_messages,
                "raw_notes": all_raw_notes,
                "tool_trace": tool_trace,
                "supervisor_messages_serialized": messages_serialized,
                "research_complete_attempt": state.get("research_complete_attempt", None),
                "ai_tool_calls": ai_tool_calls,
            }
    
    async def _execute_research_topic(self, tool_args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute research for a specific topic using a sub-agent."""
        try:
            research_topic = tool_args.get("research_topic", "")
            print(f"DEBUG: Executing research topic: {research_topic}")
            # Create research sub-agent for this topic
            sub_agent = ResearchSubAgent()
            
            # Prepare tools for sub-agent
            tools = {}
            if hasattr(self, 'rag_tool') and self.rag_tool:
                tools['rag'] = self.rag_tool
            if hasattr(self, 'websearch_tool') and self.websearch_tool:
                tools['websearch'] = self.websearch_tool
            if hasattr(self, 'retrieval_grader') and self.retrieval_grader:
                tools['retrieval_grader'] = self.retrieval_grader
            
            # Build topic and context, propagate acceptance_criteria if provided
            topic_payload = {
                "name": research_topic,
                "topic_name": research_topic,
                "topic_description": research_topic,
            }
            research_context_payload = {
                "brief_1": getattr(self, 'brief_1', {}),
                "brief_2": getattr(self, 'brief_2', {}),
                "research_brief": getattr(self, 'research_brief', ""),
            }
            # Propagate global seen URLs to sub-agent to avoid overlap
            try:
                if isinstance(self.global_seen_urls, set) and self.global_seen_urls:
                    research_context_payload["excluded_urls"] = list(self.global_seen_urls)
            except Exception:
                pass
            rc_in = tool_args.get("research_context", {}) if isinstance(tool_args, dict) else {}
            if isinstance(rc_in, dict):
                research_context_payload.update(rc_in)
            
            # Execute research
            research_result = await sub_agent.process({
                "topic": topic_payload,
                "research_context": research_context_payload,
                "tools": tools
            })
            
            print(f"DEBUG: Research result: {research_result}")
            # Update global URL history with newly retrieved evidence
            try:
                for ev in (research_result or {}).get("evidence_retrieved", []) or []:
                    meta = ev.get("metadata", {}) if isinstance(ev, dict) else {}
                    url = meta.get("url")
                    if url:
                        self.global_seen_urls.add(url)
            except Exception:
                pass
            return research_result
            
        except Exception as e:
            print(f"DEBUG: Error executing research topic {research_topic}: {e}")
            self.logger.error(f"Error executing research topic {research_topic}: {e}")
            raise RuntimeError(f"Research execution failed for topic {research_topic}: {str(e)}")
    
    def _get_notes_from_tool_calls(self, messages: List[BaseMessage]) -> List[str]:
        """Extract research notes from ToolMessage objects in supervisor message history.

        This function retrieves the compressed research findings that sub-agents
        return as ToolMessage content. When the supervisor delegates research to
        sub-agents via ConductResearch tool calls, each sub-agent returns its
        compressed findings as the content of a ToolMessage. This function
        extracts all such ToolMessage content to compile the final research notes.

        Args:
            messages: List of messages from supervisor's conversation history

        Returns:
            List of research note strings extracted from ToolMessage objects
        """
        notes = []
        for message in messages:
            if isinstance(message, ToolMessage):
                notes.append(message.content)
        return notes

    async def generate_research_topics(self, brief_1: Dict[str, Any], brief_2: Dict[str, Any]) -> List[ResearchTopic]:
        """
        Generate research topics based on combined Brief-1 and Brief-2.
        
        This method analyzes the user research goals (Brief-1) and AutoML findings (Brief-2)
        to identify research gaps and generate appropriate subtopics for investigation.
        
        Args:
            brief_1: User research goals, constraints, and target features
            brief_2: AutoML findings, biomarkers, and model insights
            
        Returns:
            List of ResearchTopic objects for investigation
        """
        try:
            self.logger.info("🎯 Generating research topics based on combined briefs...")
            
            # Create comprehensive research context
            planning_instructions = topic_planning_prompt.format(max_topics=self.max_concurrent_agents)
            research_context = f"""
Research Context Analysis:

BRIEF-1 (Research context provided by the user for the research):
- Research Objective: {brief_1.get('research_brief', 'Not specified')}
- Brief-1: {brief_1.get('brief_1', 'Not specified')}
- Target Features: {brief_1.get('target_features', [])}
- Constraints: {brief_1.get('constraints', [])}
- Assumptions: {brief_1.get('assumptions', [])}
- Open Questions: {brief_1.get('open_questions', [])}

BRIEF-2 (Biomarkers found by the data analysis tool for validation of the user's research query in the literature):
- Feature Importance Analysis: {brief_2 if isinstance(brief_2, str) else 'Not provided'}

{planning_instructions}
"""
            
            # Use the LLM to generate research topics
            sys_prompt = research_supervisor_system_prompt.format(
                date=get_today_str(),
                max_concurrent_research_units=self.max_concurrent_agents,
                max_researcher_iterations=self.max_research_iterations,
            )
            # Use prompts.topic_planning_prompt content rendered above as research_context
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=research_context)
            ]

            # DEBUG: print the exact HumanMessage sent (includes max_concurrent_agents)
            try:
                _human = messages[1]
                if isinstance(_human, HumanMessage) and isinstance(_human.content, str):
                    self.logger.info(
                        f"🔎 Supervisor HumanMessage (max_concurrent_agents={self.max_concurrent_agents}):\n{_human.content}"
                    )
            except Exception:
                pass
            
            # Get LLM response using configured BaseAgent model
            model = getattr(self, "model_with_tools", None) or getattr(self, "model", None)
            if model is None:
                raise RuntimeError("Supervisor model is not initialized")
            response = await model.ainvoke(messages)
            response_text = getattr(response, "content", str(response))

            # Persist planning trace for external consumers (deep research debug JSON)
            try:
                self.last_planning_trace = {
                    "planning_prompt": research_context,
                    "planning_response": response_text,
                }
            except Exception:
                self.last_planning_trace = {
                    "planning_prompt": research_context,
                    "planning_response": "",
                }
            
            # Parse the response to extract research topics
            research_topics = self._parse_research_topics_response(response_text)
            
            self.logger.info(f"✅ Generated {len(research_topics)} research topics")
            for topic in research_topics:
                self.logger.info(f"   📚 {topic.topic_name} (Priority: {topic.priority})")
            
            return research_topics
            
        except Exception as e:
            self.logger.error(f"Failed to generate research topics: {e}")
            # Do not return mock/default topics; propagate empty list to signal failure
            return []
    
    def _parse_research_topics_response(self, response_text: str) -> List[ResearchTopic]:
        """
        Parse the LLM response to extract structured research topics.
        
        Args:
            response_text: Raw response from the LLM
            
        Returns:
            List of parsed ResearchTopic objects
        """
        try:
            # Pre-clean: if response contains code fences, extract inner JSON; else isolate largest JSON object
            cleaned_text = response_text.strip()
            try:
                fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned_text, re.IGNORECASE)
                if fence_match:
                    cleaned_text = fence_match.group(1).strip()
            except Exception:
                pass

            if cleaned_text and (cleaned_text.count('{') >= 1 and cleaned_text.count('}') >= 1):
                first_brace = cleaned_text.find('{')
                last_brace = cleaned_text.rfind('}')
                if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                    candidate = cleaned_text[first_brace:last_brace+1]
                    try:
                        json.loads(candidate)
                        cleaned_text = candidate
                    except Exception:
                        pass

            topics: List[ResearchTopic] = []

            # 1) Try strict JSON first (array or wrapped dict)
            try:
                parsed = json.loads(cleaned_text)
                # If wrapped dict with 'topics' key
                if isinstance(parsed, dict):
                    candidates = parsed.get("topics") or parsed.get("topics_plan") or parsed.get("items")
                else:
                    candidates = parsed
                if isinstance(candidates, list):
                    for idx, item in enumerate(candidates):
                        try:
                            if isinstance(item, str):
                                name = item.strip()
                                if not name:
                                    continue
                                topics.append(ResearchTopic(
                                    topic_id=f"topic_{idx+1}",
                                    topic_name=name[:200],
                                    topic_description=f"Research on {name[:180]}",
                                    research_questions=[f"What are the key aspects of {name[:120]}?"],
                                    expected_outcomes=[f"Understanding of {name[:120]}"],
                                    priority=min(idx+1, 5),
                                    estimated_complexity='medium'
                                ))
                                continue
                            if isinstance(item, dict):
                                # Permissive field mapping
                                topic_data: Dict[str, Any] = {
                                    "topic_id": str(item.get("topic_id") or item.get("id") or f"topic_{idx+1}"),
                                    "topic_name": item.get("topic_name") or item.get("name") or item.get("title") or f"Research Topic {idx+1}",
                                    "topic_description": item.get("topic_description") or item.get("description") or "Research on the specified topic",
                                    "research_questions": item.get("research_questions") or item.get("questions") or ["What are the key aspects of this topic?"],
                                    "expected_outcomes": item.get("expected_outcomes") or item.get("outcomes") or ["Understanding of the topic area"],
                                    "priority": int(item.get("priority") or 3),
                                    "estimated_complexity": item.get("estimated_complexity") or item.get("complexity") or 'medium',
                                }
                                topics.append(ResearchTopic(**topic_data))
                        except Exception as e:
                            self.logger.warning(f"JSON topic item parse failed: {e}")
                if topics:
                    return topics[:self.max_concurrent_agents]
            except Exception:
                pass

            # 2) Try YAML-like bullets extraction (lines starting with -, *, or enumerations)
            bullet_lines: List[str] = []
            for line in cleaned_text.split('\n'):
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith('```'):
                    continue
                if (stripped.startswith('-') or stripped.startswith('*') or
                    stripped[:2] in {"1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9."}):
                    name = stripped.lstrip('-*0123456789. ').strip()
                    if len(name) >= 6:
                        bullet_lines.append(name)
            if bullet_lines:
                for idx, name in enumerate(bullet_lines[: self.max_concurrent_agents]):
                    topics.append(ResearchTopic(
                        topic_id=f"topic_{idx+1}",
                        topic_name=name[:200],
                        topic_description=f"Research on {name[:180]}",
                        research_questions=[f"What are the key aspects of {name[:120]}?"],
                        expected_outcomes=[f"Understanding of {name[:120]}"],
                        priority=min(idx+1, 5),
                        estimated_complexity='medium'
                    ))
                if topics:
                    return topics

            # 3) Original section-based heuristic parsing
            sections = cleaned_text.split('\n\n')
            for section in sections:
                if not section.strip():
                    continue
                if section.strip().startswith('```'):
                    continue
                topic_data = self._extract_topic_from_section(section)
                if topic_data:
                    try:
                        topics.append(ResearchTopic(**topic_data))
                    except Exception as e:
                        self.logger.warning(f"Failed to create topic from data: {e}")
                        continue
            if topics:
                return topics[:self.max_concurrent_agents]

            # 4) Fallback: derive topics from any text present
            topics = self._create_topics_from_text(cleaned_text)
            return topics[:self.max_concurrent_agents]

        except Exception as e:
            self.logger.error(f"Failed to parse research topics response: {e}")
            return []
    
    def _extract_topic_from_section(self, section: str) -> Optional[Dict[str, Any]]:
        """
        Extract topic information from a section of the response.
        
        Args:
            section: Text section containing topic information
            
        Returns:
            Dictionary with topic data or None if parsing fails
        """
        try:
            topic_data = {}
            
            # Extract topic ID
            id_match = re.search(r'Topic ID[:\s]+([^\n]+)', section, re.IGNORECASE)
            if id_match:
                topic_data['topic_id'] = id_match.group(1).strip()
            else:
                topic_data['topic_id'] = f"topic_{len(topic_data) + 1}"
            
            # Extract topic name
            name_match = re.search(r'Topic Name[:\s]+([^\n]+)', section, re.IGNORECASE)
            if name_match:
                topic_data['topic_name'] = name_match.group(1).strip()
            else:
                # Try to find a title-like line
                lines = section.split('\n')
                for line in lines:
                    if line.strip() and not line.startswith('-') and len(line.strip()) < 100:
                        topic_data['topic_name'] = line.strip()
                        break
                else:
                    topic_data['topic_name'] = "Research Topic"
            
            # Extract topic description
            desc_match = re.search(r'Topic Description[:\s]+([^\n]+)', section, re.IGNORECASE)
            if desc_match:
                topic_data['topic_description'] = desc_match.group(1).strip()
            else:
                topic_data['topic_description'] = "Research on the specified topic"
            
            # Extract research questions
            questions = []
            for line in section.split('\n'):
                if any(word in line.lower() for word in ['question', 'investigate', 'research']):
                    question = line.strip().lstrip('-*1234567890. ')
                    if question and len(question) > 10:
                        questions.append(question)
            
            if questions:
                topic_data['research_questions'] = questions[:3]  # Limit to 3 questions
            else:
                topic_data['research_questions'] = ["What are the key aspects of this topic?"]
            
            # Extract expected outcomes
            outcomes = []
            for line in section.split('\n'):
                if any(word in line.lower() for word in ['outcome', 'result', 'learn', 'find']):
                    outcome = line.strip().lstrip('-*1234567890. ')
                    if outcome and len(outcome) > 10:
                        outcomes.append(outcome)
            
            if outcomes:
                topic_data['expected_outcomes'] = outcomes[:3]  # Limit to 3 outcomes
            else:
                topic_data['expected_outcomes'] = ["Understanding of the topic area"]
            
            # Set default values for required fields
            topic_data['priority'] = 3  # Default priority
            topic_data['estimated_complexity'] = 'medium'  # Default complexity
            
            return topic_data
            
        except Exception as e:
            self.logger.warning(f"Failed to extract topic from section: {e}")
            return None
    
    def _create_topics_from_text(self, text: str) -> List[ResearchTopic]:
        """
        Create research topics from unstructured text as fallback.
        
        Args:
            text: Raw text to parse
            
        Returns:
            List of ResearchTopic objects
        """
        try:
            topics = []
            
            # Split text into potential topics
            lines = text.split('\n')
            current_topic = None
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Look for topic indicators
                if (line.startswith('-') or line.startswith('*') or 
                    line.startswith('1.') or line.startswith('2.') or 
                    line.startswith('3.') or line.startswith('4.') or 
                    line.startswith('5.')):
                    
                    # Save previous topic if exists
                    if current_topic:
                        topics.append(current_topic)
                    
                    # Start new topic
                    topic_name = line.lstrip('-*1234567890. ').strip()
                    if len(topic_name) > 10:
                        current_topic = ResearchTopic(
                            topic_id=f"topic_{len(topics) + 1}",
                            topic_name=topic_name,
                            topic_description=f"Research on {topic_name}",
                            research_questions=[f"What are the key aspects of {topic_name}?"],
                            expected_outcomes=[f"Understanding of {topic_name}"],
                            priority=len(topics) + 1,
                            estimated_complexity='medium'
                        )
            
            # Add the last topic
            if current_topic:
                topics.append(current_topic)
            
            return topics[:self.max_concurrent_agents]
            
        except Exception as e:
            self.logger.error(f"Failed to create topics from text: {e}")
            return []
    
    def _generate_default_topics(self, brief_1: Dict[str, Any], brief_2: Dict[str, Any]) -> List[ResearchTopic]:
        """
        Disabled: we avoid mock/hardcoded topics. Return empty list to signal no topics.
        """
        return []

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process the research supervision request using LangGraph workflow."""
        try:
            self.logger.info("Starting research supervision process")
            
            # Extract input data
            brief_1 = input_data.get("brief_1", {})
            brief_2 = input_data.get("brief_2", "")  # Now a string
            research_brief = input_data.get("research_brief", "")
            biomarkers = input_data.get("biomarkers", [])
            evidence_hooks = input_data.get("evidence_hooks", [])
            tools = input_data.get("tools", {})
            
            # Store tools for research execution
            if tools:
                self.rag_tool = tools.get("rag")
                self.websearch_tool = tools.get("websearch")
                self.retrieval_grader = tools.get("retrieval_grader")
                self.logger.info(f"Tools received: RAG={self.rag_tool is not None}, "
                               f"WebSearch={self.websearch_tool is not None}, "
                               f"Grader={self.retrieval_grader is not None}")
            else:
                self.logger.warning("No tools provided - research execution may be limited")
            
            # Store briefs for sub-agents
            self.brief_1 = brief_1
            self.brief_2 = brief_2
            self.research_brief = research_brief
            
            # Validate Brief-1 compatibility (same keys guaranteed by ScopingAgent schema)
            required_brief1_keys = {"research_brief", "brief_1", "assumptions", "open_questions", "success_metrics", "query_seeds"}
            if not isinstance(brief_1, dict) or not required_brief1_keys.issubset(brief_1.keys()):
                raise ValueError("brief_1 is missing required fields or has invalid type")
            
            # Basic Brief-2 compatibility (we expect keys used below but tolerate extras)
            # brief_2 is now a string, so we don't need to process it as a dictionary
            # biomarkers and evidence_hooks are passed separately if needed
            
            # Create initial state for LangGraph workflow
            initial_state = {
                "brief_1": brief_1,
                "brief_2": brief_2,
                "research_brief": research_brief,
                "supervisor_messages": [],
                "research_iterations": 0,
                "topics_plan": [],
                "research_strategy": "",
                "active_sub_agents": [],
                "completed_topics": [],
                "aggregated_findings": [],
                "notes": [],
                "raw_notes": []
            }
            
            # Execute LangGraph workflow with a bounded recursion limit
            final_state = await self.supervisor_agent.ainvoke(initial_state, config={"recursion_limit": 50})
            
            # Extract results
            topics_plan = final_state.get("topics_plan", [])
            research_strategy = final_state.get("research_strategy", "")
            notes = final_state.get("notes", [])
            raw_notes = final_state.get("raw_notes", [])

            # Fallback: If topics_plan is empty, attempt to parse topics from any AI messages in the final_state
            try:
                if (not topics_plan) and isinstance(final_state.get("supervisor_messages"), list):
                    for msg in final_state["supervisor_messages"]:
                        content = getattr(msg, "content", None)
                        if isinstance(content, str) and content.strip():
                            parsed_topics = self._parse_research_topics_response(content)
                            if parsed_topics:
                                topics_plan = [t.dict() if hasattr(t, "dict") else dict(t) for t in parsed_topics]
                                break
            except Exception:
                pass

            self.logger.info(f"Research supervision completed. Generated {len(topics_plan)} topics.")

            result = {
                "status": "success",
                "topics_plan": topics_plan,
                "research_strategy": research_strategy,
                "notes": notes,
                "raw_notes": raw_notes,
                "total_topics": len(topics_plan),
                "tool_trace": final_state.get("tool_trace", []),
                "final_summary": final_state.get("final_summary", ""),
            }
            # Lightweight schema check of outputs
            if not isinstance(result.get("topics_plan"), list):
                raise ValueError("topics_plan must be a list")
            return result
            
        except Exception as e:
            self.logger.error(f"Research supervision process failed: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    # Legacy methods - now handled by LangGraph workflow
    def _generate_topics_plan(self, brief_1: Dict[str, Any], brief_2: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Legacy method - now handled by LangGraph workflow."""
        self.logger.warning("_generate_topics_plan is deprecated - use LangGraph workflow instead")
        return []

    def _execute_research_topics(self, topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Legacy method - now handled by LangGraph workflow."""
        self.logger.warning("_execute_research_topics is deprecated - use LangGraph workflow instead")
        return []

    def _aggregate_research_findings(self, research_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Legacy method - now handled by LangGraph workflow."""
        self.logger.warning("_aggregate_research_findings is deprecated - use LangGraph workflow instead")
        return []

    def _assess_research_completion(self, aggregated_findings: List[Dict[str, Any]]) -> bool:
        """Legacy method - now handled by LangGraph workflow."""
        self.logger.warning("_assess_research_completion is deprecated - use LangGraph workflow instead")
        return True

    def _create_research_strategy(self, topics_plan: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Legacy method - now handled by LangGraph workflow."""
        self.logger.warning("_create_research_strategy is deprecated - use LangGraph workflow instead")
        return {}

    def get_research_status(self) -> Dict[str, Any]:
        """Get current research status."""
        return {
            "total_topics": len(self.completed_topics) + len(self.active_sub_agents),
            "completed_topics": len(self.completed_topics),
            "active_agents": len(self.active_sub_agents),
            "total_findings": len(self.research_findings),
            "evidence_count": len(self.evidence_store),
            "research_complete": len(self.completed_topics) >= 3
        } 