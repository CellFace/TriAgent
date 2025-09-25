"""
Retrieval Grader for TriAgent v2.0 Framework

This tool evaluates the relevance and quality of retrieved content:
- Relevance scoring for search results
- Content quality assessment
- Source credibility evaluation
- Result ranking and filtering
"""

import uuid
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from base_tool import QualityAssessmentTool


class RetrievalGrader(QualityAssessmentTool):
    """
    Retrieval Grader for evaluating search and retrieval results.
    
    This tool provides:
    - Relevance scoring for retrieved content
    - Content quality assessment
    - Source credibility evaluation
    - Result ranking and filtering
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the Retrieval Grader tool."""
        default_config = {
            "relevance_threshold": 0.7,
            "quality_threshold": 0.6,
            "credibility_threshold": 0.5,
            "scoring_method": "composite",  # composite, relevance_only, quality_only
            "max_score": 1.0,
            "min_score": 0.0
        }
        
        if config:
            default_config.update(config)
        
        super().__init__("retrieval_grader", default_config)
        
        # Initialize components
        self.grading_history = {}
        self.score_cache = {}
        
        self.logger.info("Retrieval Grader initialized")
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute content grading operations.
        
        Args:
            input_data: Dictionary containing:
                - content: Content to be graded
                - query: Original search query
                - context: Additional context for grading
                - grading_type: Type of grading to perform
                
        Returns:
            Dictionary containing grading results and scores
        """
        try:
            self.logger.info("Starting content grading operation")
            
            content = input_data.get("content", "")
            query = input_data.get("query", "")
            context = input_data.get("context", {})
            grading_type = input_data.get("grading_type", "comprehensive")
            
            if not content:
                raise ValueError("Content is required for grading")
            
            if not query:
                raise ValueError("Query is required for relevance assessment")
            
            # Perform grading
            grading_result = await self._grade_content(content, query, context, grading_type)
            
            # Cache result
            content_id = str(uuid.uuid4())
            self.score_cache[content_id] = grading_result
            
            # Record successful execution
            self._record_usage(success=True)
            
            self.logger.info(f"Content grading completed: {grading_result['overall_score']:.2f}")
            
            return {
                "status": "success",
                "tool_id": self.tool_id,
                "content_id": content_id,
                "grading_result": grading_result,
                "output_directory": str(self.output_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Content grading operation failed: {e}")
            self._record_usage(success=False)
            raise
    
    async def _grade_content(self, content: str, query: str, context: Dict[str, Any], 
                           grading_type: str) -> Dict[str, Any]:
        """Grade the content based on specified criteria."""
        try:
            # Calculate individual scores
            relevance_score = self._calculate_relevance_score(content, query)
            quality_score = self._calculate_quality_score(content, context)
            credibility_score = self._calculate_credibility_score(content, context)
            
            # Calculate overall score based on grading type
            overall_score = self._calculate_overall_score(
                relevance_score, quality_score, credibility_score, grading_type
            )
            
            # Determine grade and recommendation
            grade, recommendation = self._determine_grade_and_recommendation(overall_score)
            
            # Create detailed grading result
            grading_result = {
                "overall_score": overall_score,
                "grade": grade,
                "recommendation": recommendation,
                "individual_scores": {
                    "relevance": relevance_score,
                    "quality": quality_score,
                    "credibility": credibility_score
                },
                "thresholds": {
                    "relevance": self.config["relevance_threshold"],
                    "quality": self.config["quality_threshold"],
                    "credibility": self.config["credibility_threshold"]
                },
                "grading_type": grading_type,
                "timestamp": datetime.now().isoformat()
            }
            
            return grading_result
            
        except Exception as e:
            self.logger.error(f"Content grading failed: {e}")
            raise
    
    def _calculate_relevance_score(self, content: str, query: str) -> float:
        """Calculate relevance score for content given a query."""
        try:
            if not content or not query:
                return 0.0
            
            # Convert to lowercase for comparison
            content_lower = content.lower()
            query_lower = query.lower()
            
            # Split query into terms
            query_terms = [term.strip() for term in query_lower.split() if len(term.strip()) > 2]
            
            if not query_terms:
                return 0.5  # Neutral score for empty queries
            
            # Calculate term frequency and relevance
            term_matches = 0
            total_terms = len(query_terms)
            
            for term in query_terms:
                if term in content_lower:
                    # Count occurrences
                    occurrences = content_lower.count(term)
                    # Weight by frequency (log scale to avoid over-weighting)
                    import math
                    term_matches += min(occurrences, 5) / 5.0  # Cap at 5 occurrences
            
            # Calculate base relevance score
            base_score = term_matches / total_terms if total_terms > 0 else 0.0
            
            # Apply content length normalization
            content_length = len(content)
            if content_length < 100:
                length_factor = 0.8  # Penalize very short content
            elif content_length > 5000:
                length_factor = 0.9  # Slight penalty for very long content
            else:
                length_factor = 1.0  # Optimal length
            
            # Apply query complexity factor
            complexity_factor = min(len(query_terms) / 3.0, 1.0)  # More terms = higher complexity
            
            # Calculate final relevance score
            relevance_score = base_score * length_factor * complexity_factor
            
            # Ensure score is within bounds
            return max(min(relevance_score, 1.0), 0.0)
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate relevance score: {e}")
            return 0.5
    
    def _calculate_quality_score(self, content: str, context: Dict[str, Any]) -> float:
        """Calculate quality score for content."""
        try:
            if not content:
                return 0.0
            
            quality_factors = []
            
            # Content length factor
            content_length = len(content)
            if content_length >= 200:
                length_score = 1.0
            elif content_length >= 100:
                length_score = 0.8
            elif content_length >= 50:
                length_score = 0.6
            else:
                length_score = 0.3
            
            quality_factors.append(length_score)
            
            # Content structure factor
            sentences = content.split('.')
            if len(sentences) >= 3:
                structure_score = 1.0
            elif len(sentences) >= 2:
                structure_score = 0.8
            else:
                structure_score = 0.5
            
            quality_factors.append(structure_score)
            
            # Content diversity factor (unique words vs total words)
            words = content.split()
            if words:
                unique_words = len(set(words))
                diversity_score = min(unique_words / len(words), 1.0)
            else:
                diversity_score = 0.0
            
            quality_factors.append(diversity_score)
            
            # Source quality factor (if available in context)
            source_quality = context.get("source_quality", 0.7)
            quality_factors.append(source_quality)
            
            # Calculate average quality score
            quality_score = sum(quality_factors) / len(quality_factors)
            
            return max(min(quality_score, 1.0), 0.0)
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate quality score: {e}")
            return 0.5
    
    def _calculate_credibility_score(self, content: str, context: Dict[str, Any]) -> float:
        """Calculate credibility score for content."""
        try:
            if not content:
                return 0.0
            
            credibility_factors = []
            
            # Source credibility (from context)
            source_credibility = context.get("source_credibility", 0.7)
            credibility_factors.append(source_credibility)
            
            # Content objectivity factor
            subjective_words = ["opinion", "believe", "think", "feel", "suggest", "might", "could", "possibly"]
            subjective_count = sum(1 for word in subjective_words if word.lower() in content.lower())
            objectivity_score = max(0.0, 1.0 - (subjective_count * 0.1))
            credibility_factors.append(objectivity_score)
            
            # Citation factor (if available)
            citation_score = context.get("citation_score", 0.5)
            credibility_factors.append(citation_score)
            
            # Recency factor (if available)
            recency_score = context.get("recency_score", 0.7)
            credibility_factors.append(recency_score)
            
            # Calculate average credibility score
            credibility_score = sum(credibility_factors) / len(credibility_factors)
            
            return max(min(credibility_score, 1.0), 0.0)
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate credibility score: {e}")
            return 0.5
    
    def _calculate_overall_score(self, relevance_score: float, quality_score: float, 
                                credibility_score: float, grading_type: str) -> float:
        """Calculate overall score based on grading type."""
        try:
            if grading_type == "relevance_only":
                return relevance_score
            elif grading_type == "quality_only":
                return quality_score
            elif grading_type == "credibility_only":
                return credibility_score
            else:  # composite or comprehensive
                # Weighted average with relevance being most important
                weights = {
                    "relevance": 0.5,
                    "quality": 0.3,
                    "credibility": 0.2
                }
                
                overall_score = (
                    relevance_score * weights["relevance"] +
                    quality_score * weights["quality"] +
                    credibility_score * weights["credibility"]
                )
                
                return max(min(overall_score, 1.0), 0.0)
                
        except Exception as e:
            self.logger.warning(f"Failed to calculate overall score: {e}")
            return 0.5
    
    def _determine_grade_and_recommendation(self, overall_score: float) -> tuple[str, str]:
        """Determine grade and recommendation based on overall score."""
        try:
            if overall_score >= 0.9:
                grade = "A+"
                recommendation = "Excellent content, highly recommended"
            elif overall_score >= 0.8:
                grade = "A"
                recommendation = "Very good content, recommended"
            elif overall_score >= 0.7:
                grade = "B+"
                recommendation = "Good content, suitable for most purposes"
            elif overall_score >= 0.6:
                grade = "B"
                recommendation = "Acceptable content, use with caution"
            elif overall_score >= 0.5:
                grade = "C"
                recommendation = "Marginal content, consider alternatives"
            else:
                grade = "D"
                recommendation = "Poor content, not recommended"
            
            return grade, recommendation
            
        except Exception as e:
            self.logger.warning(f"Failed to determine grade: {e}")
            return "C", "Unable to determine recommendation"
    
    def get_grading_history(self) -> Dict[str, Any]:
        """Get grading history and statistics."""
        return {
            "total_gradings": len(self.grading_history),
            "recent_gradings": list(self.grading_history.values())[-5:],
            "cache_size": len(self.score_cache)
        }
    
    def clear_cache(self) -> Dict[str, Any]:
        """Clear grading result cache."""
        cache_size = len(self.score_cache)
        self.score_cache.clear()
        
        return {
            "status": "success",
            "cache_cleared": True,
            "items_removed": cache_size
        }
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Get tool capabilities and configuration."""
        return {
            "tool_name": self.tool_name,
            "tool_type": self.tool_type,
            "grading_types": ["comprehensive", "relevance_only", "quality_only", "credibility_only"],
            "thresholds": {
                "relevance": self.config["relevance_threshold"],
                "quality": self.config["quality_threshold"],
                "credibility": self.config["credibility_threshold"]
            },
            "features": ["relevance_scoring", "quality_assessment", "credibility_evaluation", "result_ranking"],
            "status": "active"
        } 