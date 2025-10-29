"""
Hallucination Grader Tool (production)

Purpose: Binary hallucination detection using an LLM grader.
Returns only:
- hallucination: 'yes' or 'no'
- unsupported_spans: list of phrases/sentences in the answer not grounded in retrieved docs
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# Ensure framework paths are importable
_TOOLS_DIR = Path(__file__).parent.parent
_FWK_DIR = _TOOLS_DIR.parent
sys.path.insert(0, str(_TOOLS_DIR))
sys.path.insert(0, str(_FWK_DIR))

from base_tool import QualityAssessmentTool

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence

# Use the central LLM configuration (handles providers/keys internally)
try:
    from ...utils.llm_config import get_llm
    _HAS_LLM_CONFIG = True
except Exception:
    _HAS_LLM_CONFIG = False


class HallucinationVerdict(BaseModel):
    """Binary hallucination verdict and unsupported spans."""

    hallucination: str = Field(description="'yes' if any content is not grounded; otherwise 'no'")
    unsupported_spans: List[str] = Field(default_factory=list, description="Minimal phrases/sentences not grounded in the provided documents")


def _build_llm_chain(model_name: str, temperature: float = 0.0, max_tokens: Optional[int] = None) -> Optional[RunnableSequence]:
    """Create the grading chain using llm_config, with structured output when supported."""
    if not _HAS_LLM_CONFIG:
        return None
    try:
        llm_kwargs: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            llm_kwargs["max_tokens"] = max_tokens
        llm = get_llm(model_name, **llm_kwargs)
        structured_llm = getattr(llm, "with_structured_output", None)
        if not callable(structured_llm):
            return None
        structured_llm = structured_llm(HallucinationVerdict)
        system_msg = (
            """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
            Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts.
            If 'no', list the minimal unsupported phrases/sentences (unsupported_spans)."""
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            (
                "human",
                "Query:\n\n{query}\n\n"
                "Documents (evidence):\n\n{documents}\n\n"
                "Answer to check:\n\n{generation}\n\n"
                "Return only a structured result indicating hallucination and unsupported spans.",
            ),
        ])
        return prompt | structured_llm
    except Exception:
        return None


class HallucinationGrader(QualityAssessmentTool):
    """Hallucination grader using an LLM for binary verdict and spans."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        default_config: Dict[str, Any] = {
            "max_documents_chars": 50000,  # cap evidence size for prompt (raised for full-text use)
            "model_name": "claude-3-7-sonnet",
        }
        if config:
            default_config.update(config)
        super().__init__("hallucination_grader", default_config)
        
        # No prebuilt chain; we build per-call to allow overrides
        if not _HAS_LLM_CONFIG:
            self.logger.info("llm_config unavailable; only JSON prompting/structured LLM supported")
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate hallucination for a generated answer against evidence.

        Expected input_data keys:
        - generated_text: str
        - evidence: List[Dict[str, Any]] or List[str] or str
        """
        try:
            generated_text = input_data.get("generated_text") or input_data.get("generation")
            evidence = input_data.get("evidence") or input_data.get("documents")
            if not generated_text:
                raise ValueError("'generated_text' is required")

            documents_text = self._format_documents(evidence)
            query_text = input_data.get("query", "")

            # Model overrides per-call
            model_name = input_data.get("model_name", self.config.get("model_name", "gpt-4o"))
            temperature = input_data.get("temperature", 0.0)
            max_tokens = input_data.get("max_tokens")

            chain = _build_llm_chain(model_name, temperature=temperature, max_tokens=max_tokens)
            if chain is not None:
                result: HallucinationVerdict = await chain.ainvoke({
                    "query": query_text,
                    "documents": documents_text,
                    "generation": generated_text,
                })
                verdict = {
                    "hallucination": result.hallucination.strip().lower(),
                    "unsupported_spans": [s.strip() for s in (result.unsupported_spans or []) if s and s.strip()],
                }
            else:
                # JSON prompting fallback using llm_config if available
                verdict = await self._json_prompting_verdict(
                    model_name, query_text, documents_text, generated_text, temperature=temperature, max_tokens=max_tokens
                )
                if verdict is None:
                    # Try a more robust fallback method
                    verdict = await self._robust_fallback_verdict(
                        model_name, query_text, documents_text, generated_text, temperature=temperature, max_tokens=max_tokens
                    )
                    if verdict is None:
                        raise RuntimeError("LLM unavailable or all fallback methods failed. Heuristic fallback is disabled.")

            # Normalize output strictly to yes/no
            if verdict["hallucination"] not in {"yes", "no"}:
                verdict["hallucination"] = "yes" if verdict["unsupported_spans"] else "no"

            self._record_usage(success=True)
            return {
                "status": "success",
                "tool_id": self.tool_id,
                **verdict,
            }
        except Exception as e:
            self.logger.error(f"Hallucination grading failed: {e}")
            self._record_usage(success=False)
            return {"status": "error", "error": str(e), "tool_id": self.tool_id}

    def _format_documents(self, evidence: Optional[Any]) -> str:
        if evidence is None:
            return ""
        try:
            # Accept str, list[str], list[dict]
            if isinstance(evidence, str):
                docs = evidence
            elif isinstance(evidence, list):
                chunks: List[str] = []
                for idx, item in enumerate(evidence, 1):
                    if isinstance(item, dict):
                        metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
                        title = item.get("title") or metadata.get("title") or f"Doc {idx}"
                        content = item.get("content") or item.get("text") or ""
                        source = item.get("source") or metadata.get("source")
                        doi = metadata.get("doi")
                        header = f"[{idx}] {title}"
                        if source:
                            header += f" | source: {source}"
                        if doi:
                            header += f" | doi: {doi}"
                        chunks.append(f"{header}\n{content}")
                    else:
                        chunks.append(str(item))
                docs = "\n\n".join(chunks)
            else:
                docs = str(evidence)
            max_len = int(self.config.get("max_documents_chars", 20000))
            return docs[:max_len]
        except Exception:
            return ""

    # Heuristic fallback intentionally removed to enforce LLM/JSON-based grading only

    async def _json_prompting_verdict(self, model_name: str, query_text: str, documents_text: str, generation: str, *, temperature: float = 0.0, max_tokens: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Fallback that asks the LLM to emit strict JSON and parses it."""
        if not _HAS_LLM_CONFIG:
            return None
        try:
            llm_kwargs: Dict[str, Any] = {"temperature": temperature}
            if max_tokens is not None:
                llm_kwargs["max_tokens"] = max_tokens
            llm = get_llm(model_name, **llm_kwargs)
            
            # More explicit system prompt with examples
            system_msg = (
                "You are a strict grader checking whether an LLM's answer is fully grounded in the provided documents. "
                "You MUST respond with ONLY a valid JSON object. No other text, no explanations, no markdown formatting.\n\n"
                "Required JSON structure:\n"
                "{\n"
                '  "hallucination": "yes" or "no",\n'
                '  "unsupported_spans": ["phrase 1", "phrase 2", "phrase 3"]\n'
                "}\n\n"
                "Examples:\n"
                '{"hallucination": "no", "unsupported_spans": []}\n'
                '{"hallucination": "yes", "unsupported_spans": ["This specific claim", "That unsupported statement"]}'
            )
            
            human_msg = (
                f"Query:\n\n{query_text}\n\n"
                f"Documents (evidence):\n\n{documents_text}\n\n"
                f"Answer to check:\n\n{generation}\n\n"
                "Return ONLY the JSON object with no additional text or formatting."
            )

            from langchain_core.messages import SystemMessage, HumanMessage
            resp = await llm.ainvoke([SystemMessage(content=system_msg), HumanMessage(content=human_msg)])
            content = resp.content if hasattr(resp, "content") else str(resp)
            
            # Clean the response content
            content = content.strip()
            
            # Try to extract JSON if the response contains extra text
            if content.startswith('```json'):
                content = content.split('```json')[1]
            if content.endswith('```'):
                content = content.rsplit('```', 1)[0]
            content = content.strip()
            
            # Parse JSON
            data = json.loads(content)
            
            # Validate and normalize the data
            hallucination = str(data.get("hallucination", "")).strip().lower()
            unsupported = data.get("unsupported_spans", [])
            
            # Ensure unsupported_spans is a list
            if not isinstance(unsupported, list):
                if isinstance(unsupported, str):
                    # If it's a string, try to split it into a list
                    unsupported = [unsupported.strip()] if unsupported.strip() else []
                else:
                    unsupported = []
            
            # Normalize hallucination field
            if hallucination not in {"yes", "no"}:
                hallucination = "yes" if unsupported else "no"
            
            # Clean and validate unsupported spans
            cleaned_spans = []
            for span in unsupported:
                if isinstance(span, str) and span.strip():
                    cleaned_spans.append(span.strip())
            
            return {
                "hallucination": hallucination, 
                "unsupported_spans": cleaned_spans
            }
            
        except json.JSONDecodeError as e:
            # Log the problematic response for debugging
            print(f"⚠️ JSON parsing failed: {e}")
            print(f"Raw LLM response: {content[:200]}...")
            return None
        except Exception as e:
            print(f"⚠️ JSON prompting failed: {e}")
            return None
    
    async def _robust_fallback_verdict(self, model_name: str, query_text: str, documents_text: str, generation: str, *, temperature: float = 0.0, max_tokens: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Most robust fallback that can handle malformed LLM responses."""
        if not _HAS_LLM_CONFIG:
            return None
        try:
            llm_kwargs: Dict[str, Any] = {"temperature": temperature}
            if max_tokens is not None:
                llm_kwargs["max_tokens"] = max_tokens
            llm = get_llm(model_name, **llm_kwargs)
            
            # Very simple prompt that's less likely to fail
            system_msg = (
                "You are a fact-checker. Answer with ONLY two lines:\n"
                "Line 1: 'yes' or 'no' (is there unsupported content?)\n"
                "Line 2: List unsupported phrases separated by '|' (or 'none' if none)"
            )
            
            human_msg = (
                f"Query: {query_text}\n\n"
                f"Evidence: {documents_text[:1000]}...\n\n"
                f"Answer to check: {generation[:1000]}...\n\n"
                "Respond with ONLY two lines as specified."
            )

            from langchain_core.messages import SystemMessage, HumanMessage
            resp = await llm.ainvoke([SystemMessage(content=system_msg), HumanMessage(content=human_msg)])
            content = resp.content if hasattr(resp, "content") else str(resp)
            
            # Parse the simple response format
            lines = [line.strip() for line in content.strip().split('\n') if line.strip()]
            
            if len(lines) >= 2:
                hallucination = lines[0].lower().strip()
                spans_text = lines[1].lower().strip()
                
                # Determine hallucination
                if hallucination in ['yes', 'true', '1']:
                    hallucination = 'yes'
                else:
                    hallucination = 'no'
                
                # Parse unsupported spans
                if spans_text in ['none', 'no', '']:
                    unsupported_spans = []
                else:
                    # Split by | and clean
                    spans = [span.strip() for span in spans_text.split('|') if span.strip()]
                    unsupported_spans = spans
                
                return {
                    "hallucination": hallucination,
                    "unsupported_spans": unsupported_spans
                }
            else:
                # Fallback to default
                return {
                    "hallucination": "yes",  # Assume hallucination if we can't parse
                    "unsupported_spans": ["Unable to parse LLM response"]
                }
                
        except Exception as e:
            print(f"⚠️ Robust fallback failed: {e}")
            return None


# Convenience API for reuse in other scripts
async def grade_hallucination_async(
    *,
    documents: List[Dict[str, Any]] | str,
    generation: str,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    max_tokens: Optional[int] = 800,
) -> Dict[str, Any]:
    grader = HallucinationGrader(config={"model_name": model_name})
    return await grader.execute({
        "generated_text": generation,
        "evidence": documents,
        "model_name": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
    })


def grade_hallucination(
    *,
    documents: List[Dict[str, Any]] | str,
    generation: str,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    max_tokens: Optional[int] = 800,
) -> Dict[str, Any]:
    import asyncio
    return asyncio.run(grade_hallucination_async(
        documents=documents,
        generation=generation,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    ))