import asyncio
import uuid
import boto3
from botocore.exceptions import ClientError
from typing import Dict, Any, List, Optional, Literal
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
from core.configuration import load_configuration
from .research_sub_agent import ResearchSubAgent
from graph.state import ResearchSupervisorState, TopicPlan, ResearchFinding
from core import research_supervisor_system_prompt, topic_planning_prompt, get_today_str, get_timestamp, think_tool
from graph.state import ConductResearch, ResearchComplete

# Unified LLM access (Bedrock/OpenAI) via structured config
from utils.llm_config import get_llm, list_models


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
        
        context_message = f"""
Research Context:
Brief-1: {brief_1_text}
Brief-2: {brief_2_text}
Research Brief: {research_brief_text}

Please analyze this research context and decide on the next steps.
"""
        
        # Create proper message structure (LLM will propose topics via tool calls)
        messages = [SystemMessage(content=system_message)]
        
        # Add context as a human message
        if context_message.strip():
            messages.append(HumanMessage(content=context_message))
        
        # Add any existing supervisor messages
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
        return Command(
            goto="supervisor_tools",
            update={
                "supervisor_messages": [response],
                "research_iterations": state.get("research_iterations", 0) + 1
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
        
        # Handle ResearchComplete tool call immediately
        if research_complete:
            print("DEBUG: ResearchComplete tool called, ending workflow")
            should_end = True
            next_step = "__end__"
            
            # Create ToolMessage to close out the ResearchComplete call
            tool_messages = []
            for tool_call in most_recent_message.tool_calls:
                if tool_call["name"] == "ResearchComplete":
                    tool_result = tool_call["args"].get("completion_summary", "Research completed successfully.")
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

        if exceeded_iterations or no_tool_calls:
            should_end = True
            next_step = "__end__"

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
                        self._execute_research_topic(tool_call["args"].get("research_topic", ""))
                        for tool_call in allowed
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

                    # Heuristic stop: end after first batch of research results to avoid infinite loops
                    should_end = True
                    next_step = "__end__"

            except Exception as e:
                self.logger.error(f"Error in supervisor tools: {e}")
                should_end = True
                next_step = "__end__"

        # Single return point with appropriate state updates
        if should_end:
            # Combine existing messages with tool messages for proper validation
            all_messages = supervisor_messages + tool_messages
            return {
                # Ensure tool messages are recorded to close out any pending tool_calls
                "supervisor_messages": all_messages,
                # Include any new tool messages when extracting notes
                "notes": self._get_notes_from_tool_calls(supervisor_messages + tool_messages),
                "research_brief": state.get("research_brief", "")
            }
        else:
            # If no tool messages were produced, avoid infinite loops and end
            if not tool_messages:
                return {
                    "notes": self._get_notes_from_tool_calls(supervisor_messages),
                    "research_brief": state.get("research_brief", "")
                }
            # Combine existing messages with tool messages for proper validation
            all_messages = supervisor_messages + tool_messages
            return {
                "supervisor_messages": all_messages,
                "raw_notes": all_raw_notes
            }
    
    async def _execute_research_topic(self, research_topic: str) -> Dict[str, Any]:
        """Execute research for a specific topic using a sub-agent."""
        try:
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
            
            # Execute research
            research_result = await sub_agent.process({
                "topic": {"name": research_topic, "description": research_topic},
                "research_context": {
                    "brief_1": getattr(self, 'brief_1', {}),
                    "brief_2": getattr(self, 'brief_2', {}),
                    "research_brief": getattr(self, 'research_brief', "")
                },
                "tools": tools
            })
            
            print(f"DEBUG: Research result: {research_result}")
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
            research_context = f"""
Research Context Analysis:

BRIEF-1 (User Research Goals):
- Research Objective: {brief_1.get('research_brief', 'Not specified')}
- Brief-1: {brief_1.get('brief_1', 'Not specified')}
- Target Features: {brief_1.get('target_features', [])}
- Constraints: {brief_1.get('constraints', [])}
- Assumptions: {brief_1.get('assumptions', [])}
- Open Questions: {brief_1.get('open_questions', [])}

BRIEF-2 (AutoML Findings):
- Feature Importance Analysis: {brief_2 if isinstance(brief_2, str) else 'Not provided'}

Based on this combined information, identify research subtopics that need investigation.
"""
            
            # Use the LLM to generate research topics
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=f"""
{research_context}

Please analyze the research context and generate a comprehensive list of research subtopics.
Each subtopic should:
1. Address a specific aspect of the research question
2. Be independent enough to research separately
3. Contribute to overall research completeness
4. Have clear research questions and expected outcomes
5. Be based on the combination of user goals and AutoML findings

Generate {self.max_concurrent_agents} research topics with the following structure:
- Topic ID (unique identifier)
- Topic Name (descriptive title)
- Topic Description (detailed explanation)
- Research Questions (specific questions to investigate)
- Expected Outcomes (what we expect to learn)
- Priority Level (1=highest, 5=lowest)
- Estimated Complexity (low/medium/high)

Focus on topics that will provide comprehensive coverage of the research area.
""")
            ]
            
            # Get LLM response
            response = await self.llm.ainvoke(messages)
            response_text = response.content
            
            # Parse the response to extract research topics
            research_topics = self._parse_research_topics_response(response_text)
            
            self.logger.info(f"✅ Generated {len(research_topics)} research topics")
            for topic in research_topics:
                self.logger.info(f"   📚 {topic.topic_name} (Priority: {topic.priority})")
            
            return research_topics
            
        except Exception as e:
            self.logger.error(f"Failed to generate research topics: {e}")
            # Return default topics as fallback
            return self._generate_default_topics(brief_1, brief_2)
    
    def _parse_research_topics_response(self, response_text: str) -> List[ResearchTopic]:
        """
        Parse the LLM response to extract structured research topics.
        
        Args:
            response_text: Raw response from the LLM
            
        Returns:
            List of parsed ResearchTopic objects
        """
        try:
            topics = []
            
            # Split response into sections
            sections = response_text.split('\n\n')
            
            for section in sections:
                if not section.strip():
                    continue
                    
                # Try to extract topic information
                topic_data = self._extract_topic_from_section(section)
                if topic_data:
                    try:
                        topic = ResearchTopic(**topic_data)
                        topics.append(topic)
                    except Exception as e:
                        self.logger.warning(f"Failed to create topic from data: {e}")
                        continue
            
            # If parsing failed, create topics from the text
            if not topics:
                topics = self._create_topics_from_text(response_text)
            
            return topics[:self.max_concurrent_agents]
            
        except Exception as e:
            self.logger.error(f"Failed to parse research topics response: {e}")
            return self._generate_default_topics({}, {})
    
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
        Generate default research topics when the main method fails.
        
        Args:
            brief_1: User research goals
            brief_2: AutoML findings
            
        Returns:
            List of default ResearchTopic objects
        """
        try:
            # Create basic topics based on available information
            default_topics = []
            
            # Topic 1: General research on the main objective
            if brief_1.get('research_brief'):
                default_topics.append(ResearchTopic(
                    topic_id="topic_1",
                    topic_name="General Research on Main Objective",
                    topic_description=f"Comprehensive research on {brief_1.get('research_brief', 'the research topic')}",
                    research_questions=["What is the current state of knowledge?", "What are the key challenges?"],
                    expected_outcomes=["Literature review", "Challenge identification"],
                    priority=1,
                    estimated_complexity='medium'
                ))
            
            # Topic 2: Biomarker analysis (if available)
            # Note: brief_2 is now a string, so we'll always include biomarker analysis
            if brief_2 and isinstance(brief_2, str):
                default_topics.append(ResearchTopic(
                    topic_id="topic_2",
                    topic_name="Biomarker Analysis and Validation",
                    topic_description="Research on identified biomarkers and their validation",
                    research_questions=["How reliable are the identified biomarkers?", "What validation methods exist?"],
                    expected_outcomes=["Biomarker reliability assessment", "Validation methodology"],
                    priority=2,
                    estimated_complexity='high'
                ))
            
            # Topic 3: Clinical implementation
            default_topics.append(ResearchTopic(
                topic_id="topic_3",
                topic_name="Clinical Implementation Strategies",
                topic_description="Research on implementing findings in clinical practice",
                research_questions=["How can findings be implemented?", "What are the barriers?"],
                expected_outcomes=["Implementation roadmap", "Barrier identification"],
                priority=3,
                estimated_complexity='medium'
            ))
            
            return default_topics[:self.max_concurrent_agents]
            
        except Exception as e:
            self.logger.error(f"Failed to generate default topics: {e}")
            # Return minimal topic
            return [ResearchTopic(
                topic_id="topic_1",
                topic_name="General Research",
                topic_description="Research on the specified topic",
                research_questions=["What are the key aspects to investigate?"],
                expected_outcomes=["Comprehensive understanding"],
                priority=1,
                estimated_complexity='medium'
            )]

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
            
            self.logger.info(f"Research supervision completed. Generated {len(topics_plan)} topics.")
            
            result = {
                "status": "success",
                "topics_plan": topics_plan,
                "research_strategy": research_strategy,
                "notes": notes,
                "raw_notes": raw_notes,
                "total_topics": len(topics_plan)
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