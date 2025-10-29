"""
Scoping Agent for TriAgent Framework

This agent handles research goal clarification and initial brief generation.
It ensures research goals are specific, measurable, and actionable.
"""

import uuid
import json
from typing import Dict, Any, List, Optional
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from .base_agent import BaseAgent, AgentConfig
try:
    from ..core.configuration import load_configuration
    from ..graph.state import ScopingState, Brief1
    from ..core import (
        clarify_with_user_instructions, 
        transform_messages_into_research_topic_prompt,
        scoping_agent_system_prompt,
        get_today_str, 
        get_timestamp
    )
except ImportError:
    from core.configuration import load_configuration
    from graph.state import ScopingState, Brief1
    from core import (
        clarify_with_user_instructions, 
        transform_messages_into_research_topic_prompt,
        scoping_agent_system_prompt,
        get_today_str, 
        get_timestamp
    )


class ClarificationResponse(BaseModel):
    """Response from clarification assessment."""
    need_clarification: bool = Field(description="Whether clarification is needed")
    question: str = Field(description="Clarifying question if needed")
    verification: str = Field(description="Verification message if no clarification needed")


class ResearchBriefResponse(BaseModel):
    """Response from research brief generation."""
    research_brief: str = Field(description="Comprehensive research brief")
    brief_1: str = Field(description="Brief-1 research goal")
    assumptions: List[str] = Field(description="List of assumptions")
    open_questions: List[str] = Field(description="List of open questions")
    success_metrics: List[str] = Field(description="Success metrics for the research")
    query_seeds: List[str] = Field(description="Initial query seeds for research")


class ScopingAgent(BaseAgent):
    """
    Scoping Agent for research goal clarification and brief generation.
    
    This agent is responsible for:
    1. Assessing if the user's research goal needs clarification
    2. Generating a comprehensive research brief (Brief-1)
    3. Identifying key assumptions and research constraints
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the scoping agent."""
        cfg = load_configuration()
        default_config = AgentConfig(
            model_name=cfg.research_model,
            temperature=cfg.research_temperature,
            system_prompt=scoping_agent_system_prompt,
            tools=[],
            memory_enabled=True,
            output_dir="data/output"
        )
        
        if config:
            # Merge with default config
            for key, value in config.items():
                if key in default_config:
                    default_config[key] = value
        
        super().__init__("scoping_agent", default_config)
        
        self.logger.info("Scoping Agent initialized")
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the scoping request and generate Brief-1.
        
        Args:
            input_data: Dictionary containing user research goal and context
            
        Returns:
            Dictionary containing Brief-1 and scoping results
        """
        try:
            self.logger.info("Starting scoping process")
            
            # Extract input data
            user_research_goal = input_data.get("user_research_goal", "")
            raw_data_path = input_data.get("raw_data_path")
            context = input_data.get("context", {})
            
            if not user_research_goal:
                raise ValueError("User research goal is required")
            
            # Step 1: Assess if clarification is needed
            clarification_needed = await self._assess_clarification_needs(user_research_goal, context)
            
            if clarification_needed:
                return {
                    "status": "clarification_needed",
                    "clarification_question": clarification_needed,
                    "brief_1": None
                }
            
            # Step 2: Generate comprehensive research brief
            brief_1 = await self._generate_research_brief(user_research_goal, context)
            
            # Step 3: Create scoping state
            scoping_state = ScopingState(
                user_messages=[HumanMessage(content=user_research_goal)],
                research_brief=brief_1["research_brief"],
                brief_1=brief_1["brief_1"],
                assumptions=brief_1["assumptions"],
                open_questions=brief_1["open_questions"],
                needs_clarification=False,
                clarification_question=None
            )
            
            self.logger.info("Scoping process completed successfully")
            
            return {
                "status": "success",
                "brief_1": brief_1,
                "scoping_state": scoping_state
            }
            
        except Exception as e:
            self.logger.error(f"Scoping process failed: {e}")
            raise
    
    async def _assess_clarification_needs(self, research_goal: str, context: Dict[str, Any]) -> Optional[str]:
        """
        Assess if the research goal needs clarification.
        
        Args:
            research_goal: User's research goal
            context: Additional context
            
        Returns:
            Clarifying question if needed, None if no clarification needed
        """
        try:
            self.logger.info("Assessing clarification needs")
            
            # Prepare messages for clarification assessment
            messages = [
                SystemMessage(content=clarify_with_user_instructions.format(
                    messages=research_goal,
                    date=get_today_str()
                )),
                HumanMessage(content=research_goal)
            ]
            
            # Use structured output for deterministic response
            try:
                response = await self.model_with_tools.ainvoke(messages)
                raw = getattr(response, "content", "") or ""
                # Fast-path strict JSON parse
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    # Robust fallback: extract the first JSON object from raw text
                    import re
                    match = re.search(r"\{[\s\S]*\}", raw)
                    if not match:
                        return self._simple_clarification_assessment(research_goal)
                    try:
                        parsed = json.loads(match.group(0))
                    except Exception:
                        return self._simple_clarification_assessment(research_goal)

                need_flag = bool(parsed.get("need_clarification", False))
                question = parsed.get("question") if isinstance(parsed.get("question"), str) else None
                if need_flag:
                    return question or "Please provide more details about your research goal."
                return None
                
            except Exception as e:
                self.logger.warning(f"Structured output failed: {e}")
                # No fallback permitted; require LLM success
                raise
                
        except Exception as e:
            self.logger.error(f"Clarification assessment failed: {e}")
            return None
    
    def _simple_clarification_assessment(self, research_goal: str) -> Optional[str]:
        """
        Simple keyword-based clarification assessment.
        
        Args:
            research_goal: User's research goal
            
        Returns:
            Clarifying question if needed, None if no clarification needed
        """
        # Check for vague terms that might need clarification
        vague_terms = [
            "something", "things", "stuff", "etc", "and so on",
            "various", "many", "several", "some", "few"
        ]
        
        research_goal_lower = research_goal.lower()
        
        for term in vague_terms:
            if term in research_goal_lower:
                return f"Could you be more specific about what you mean by '{term}' in your research goal?"
        
        # Check for very short goals
        if len(research_goal.strip()) < 20:
            return "Your research goal seems quite brief. Could you provide more details about what you want to research?"
        
        return None
    
    async def _generate_research_brief(self, research_goal: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a comprehensive research brief (Brief-1).
        
        Args:
            research_goal: User's research goal
            context: Additional context
            
        Returns:
            Dictionary containing Brief-1 components
        """
        try:
            self.logger.info("Generating research brief")
            
            # Prepare messages for brief generation
            messages = [
                SystemMessage(content=transform_messages_into_research_topic_prompt.format(
                    messages=research_goal,
                    date=get_today_str()
                )),
                HumanMessage(content=research_goal)
            ]
            
            # Generate research brief
            response = await self.model_with_tools.ainvoke(messages)
            
            # Parse and structure the response with schema validation
            brief_1 = self._parse_research_brief(response.content, research_goal, context)
            
            self.logger.info("Research brief generated successfully")
            return brief_1
            
        except Exception as e:
            self.logger.error(f"Research brief generation failed: {e}")
            raise
    
    def _parse_research_brief(self, response_content: str, original_goal: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse the model response into structured Brief-1.
        
        Args:
            response_content: Raw model response
            original_goal: Original user research goal
            context: Additional context
            
        Returns:
            Structured Brief-1
        """
        # 1) Try to parse as JSON and validate via Pydantic
        import re, json as _json
        raw = response_content or ""
        candidate = None
        try:
            candidate = _json.loads(raw)
        except Exception:
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                try:
                    candidate = _json.loads(match.group(0))
                except Exception:
                    candidate = None
        if isinstance(candidate, dict):
            try:
                model = ResearchBriefResponse(
                    research_brief=str(candidate.get("research_brief", raw) or raw),
                    brief_1=str(candidate.get("brief_1", raw) or raw),
                    assumptions=[str(x) for x in candidate.get("assumptions", [])] or self._extract_assumptions(raw),
                    open_questions=[str(x) for x in candidate.get("open_questions", [])] or self._extract_open_questions(raw),
                    success_metrics=[str(x) for x in candidate.get("success_metrics", [])] or self._extract_success_metrics(raw),
                    query_seeds=[str(x) for x in candidate.get("query_seeds", [])] or self._extract_query_seeds(raw),
                )
                return model.dict()
            except ValidationError as ve:
                self.logger.warning(f"Brief JSON failed validation, falling back to heuristic parse: {ve}")
        
        # 2) No heuristic fallback: enforce structured JSON from LLM
        raise ValueError("Research brief JSON parsing/validation failed")
    
    def _extract_assumptions(self, text: str) -> List[str]:
        """Extract assumptions from text."""
        assumptions = []
        
        # Look for assumption indicators
        assumption_indicators = [
            "assume", "assumption", "assuming", "presume", "presumably",
            "likely", "probably", "typically", "usually", "generally"
        ]
        
        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            for indicator in assumption_indicators:
                if indicator in line_lower:
                    assumptions.append(line.strip())
                    break
        
        if not assumptions:
            assumptions = ["Research will be conducted using standard scientific methods"]
        
        return assumptions[:5]  # Limit to 5 assumptions
    
    def _extract_open_questions(self, text: str) -> List[str]:
        """Extract open questions from text."""
        questions = []
        
        # Look for question indicators
        question_indicators = [
            "?", "question", "uncertain", "unknown", "unclear",
            "need to investigate", "requires further study"
        ]
        
        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            for indicator in question_indicators:
                if indicator in line_lower:
                    questions.append(line.strip())
                    break
        
        if not questions:
            questions = ["What are the key factors influencing the research outcome?"]
        
        return questions[:5]  # Limit to 5 questions
    
    def _extract_success_metrics(self, text: str) -> List[str]:
        """Extract success metrics from text."""
        metrics = []
        
        # Look for metric indicators
        metric_indicators = [
            "metric", "measure", "success", "outcome", "result",
            "goal", "objective", "target", "benchmark"
        ]
        
        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            for indicator in metric_indicators:
                if indicator in line_lower:
                    metrics.append(line.strip())
                    break
        
        if not metrics:
            metrics = ["Comprehensive understanding of the research topic"]
        
        return metrics[:5]  # Limit to 5 metrics
    
    def _extract_query_seeds(self, text: str) -> List[str]:
        """Extract query seeds from text."""
        seeds = []
        
        # Look for key terms and concepts
        key_terms = []
        
        # Extract potential key terms (words that might be important)
        words = text.split()
        for word in words:
            word_clean = word.strip('.,!?;:').lower()
            if len(word_clean) > 4 and word_clean not in key_terms:
                key_terms.append(word_clean)
        
        # Create query seeds from key terms
        for term in key_terms[:10]:  # Limit to 10 terms
            seeds.append(f"research {term}")
        
        if not seeds:
            seeds = ["research methodology", "current state of the field"]
        
        return seeds[:5]  # Limit to 5 seeds
    
    def _create_fallback_brief(self, research_goal: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a fallback Brief-1 when parsing fails.
        
        Args:
            research_goal: User's research goal
            context: Additional context
            
        Returns:
            Basic Brief-1 structure
        """
        self.logger.info("Creating fallback research brief")
        
        return {
            "research_brief": f"Research goal: {research_goal}",
            "brief_1": research_goal,
            "assumptions": [
                "Research will be conducted using standard scientific methods",
                "Available resources and time constraints will be considered"
            ],
            "open_questions": [
                "What are the key factors influencing the research outcome?",
                "What are the current limitations in this field?"
            ],
            "success_metrics": [
                "Comprehensive understanding of the research topic",
                "Identification of key insights and findings"
            ],
            "query_seeds": [
                "research methodology",
                "current state of the field",
                "key challenges and opportunities"
            ]
        }
    
    async def handle_clarification_response(self, user_response: str, original_goal: str | None = None) -> Dict[str, Any]:
        """
        Handle user's response to clarification questions.
        
        Args:
            user_response: User's response to clarification
            
        Returns:
            Updated scoping results
        """
        try:
            self.logger.info("Handling clarification response")
            
            # Add user response to conversation history
            self.add_message(HumanMessage(content=user_response))
            
            # Generate updated research brief using both the original goal and the user's clarification
            combined_context = {}
            if original_goal and isinstance(original_goal, str):
                combined_input = f"Original goal: {original_goal}\nClarification: {user_response}"
            else:
                combined_input = user_response
            updated_brief = await self._generate_research_brief(combined_input, combined_context)
            
            return {
                "status": "success",
                "brief_1": updated_brief,
                "clarification_resolved": True
            }
            
        except Exception as e:
            self.logger.error(f"Failed to handle clarification response: {e}")
            raise 