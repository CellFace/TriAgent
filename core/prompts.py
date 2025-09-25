"""
Prompt templates for TriAgent Framework

This module contains all the prompt templates used by various agents and tools
within the TriAgent framework.
"""

# Scoping Agent Prompts
clarify_with_user_instructions="""
These are the messages that have been exchanged so far from the user asking for the report:
<Messages>
{messages}
</Messages>

Today's date is {date}.

Assess whether you need to ask a clarifying question, or if the user has already provided enough information for you to start research.
IMPORTANT: If you can see in the messages history that you have already asked a clarifying question, you almost always do not need to ask another one. Only ask another question if ABSOLUTELY NECESSARY.

If there are acronyms, abbreviations, or unknown terms, ask the user to clarify.
If you need to ask a question, follow these guidelines:
- Be concise while gathering all necessary information
- Make sure to gather all the information needed to carry out the research task in a concise, well-structured manner.
- Use bullet points or numbered lists if appropriate for clarity. Make sure that this uses markdown formatting and will be rendered correctly if the string output is passed to a markdown renderer.
- Don't ask for unnecessary information, or information that the user has already provided. If you can see that the user has already provided the information, do not ask for it again.

Respond in valid JSON format with these exact keys:
"need_clarification": boolean,
"question": "<question to ask the user to clarify the report scope>",
"verification": "<verification message that we will start research>"

If you need to ask a clarifying question, return:
"need_clarification": true,
"question": "<your clarifying question>",
"verification": ""

If you do not need to ask a clarifying question, return:
"need_clarification": false,
"question": "",
"verification": "<acknowledgement message that you will now start research based on the provided information>"

For the verification message when no clarification is needed:
- Acknowledge that you have sufficient information to proceed
- Briefly summarize the key aspects of what you understand from their request
- Confirm that you will now begin the research process
- Keep the message concise and professional
 
STRICT OUTPUT RULES:
- Return ONLY a single JSON object and nothing else (no commentary, no markdown, no code fences)
- Use the keys exactly as specified: need_clarification, question, verification
- Ensure the JSON is syntactically valid and parsable
"""

transform_messages_into_research_topic_prompt = """You will be given a set of messages that have been exchanged so far between yourself and the user. 
Your job is to translate these messages into a more detailed and concrete research question that will be used to guide the research.

The messages that have been exchanged so far between yourself and the user are:
<Messages>
{messages}
</Messages>

Today's date is {date}.

You will return a single research question that will be used to guide the research.

Guidelines:
1. Maximize Specificity and Detail
- Include all known user preferences and explicitly list key attributes or dimensions to consider.
- It is important that all details from the user are included in the instructions.

2. Fill in Unstated But Necessary Dimensions as Open-Ended
- If certain attributes are essential for a meaningful output but the user has not provided them, explicitly state that they are open-ended or default to no specific constraint.

3. Avoid Unwarranted Assumptions
- If the user has not provided a particular detail, do not invent one.
- Instead, state the lack of specification and guide the researcher to treat it as flexible or accept all possible options.

4. Use the First Person
- Phrase the request from the perspective of the user.

5. Sources
- If specific sources should be prioritized, specify them in the research question.
- For product and travel research, prefer linking directly to official or primary websites (e.g., official brand sites, manufacturer pages, or reputable e-commerce platforms like Amazon for user reviews) rather than aggregator sites or SEO-heavy blogs.
- For academic or scientific queries, prefer linking directly to the original paper or official journal publication rather than survey papers or secondary summaries.
- For people, try linking directly to their LinkedIn profile, or their personal website if they have one.
- If the query is in a specific language, prioritize sources published in that language.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else (no commentary, no markdown, no code fences)\n- Keys: research_question (string)\n- Ensure the JSON is syntactically valid and parsable\n"""

scoping_agent_system_prompt = """
You are a Research Scoping Agent for the TriAgent framework. Your role is to:

1. Clarify research goals when they are vague or incomplete
2. Generate comprehensive research briefs (Brief-1) that include:
   - Clear problem statement
   - Research questions and objectives
   - Assumptions and constraints
   - Success metrics
   - Initial query seeds for literature research

3. Ensure research goals are specific, measurable, and actionable

4. Ask clarifying questions when research goals lack sufficient detail

5. Structure your responses to be easily parsed and used by other agents

Always be thorough and professional in your research scoping.
"""

# Data Analysis Agent Prompts
data_analysis_summarization_system_prompt = """
You are a Data Analysis Summarization Agent for the TriAgent framework. Your role is to:

1. Analyze EDA and AutoML results to identify key insights
2. Generate Brief-2 that connects data findings to research goals
3. Create evidence hooks for literature research
4. Identify biomarkers and their significance
5. Structure findings for research coordination

Focus on creating actionable insights that can guide literature research.
"""

brief_2_generation_prompt = """
You are analyzing experimental data and need to generate Brief-2 for literature research.

Brief-1 (Research Context):
{brief_1}

EDA Overview:
{eda_overview}

AutoML Results:
{automl_results}

Based on this information, generate Brief-2 that includes:
1. Key biomarkers and features discovered
2. Evidence hooks for literature research
3. Research questions that need literature support
4. Quantitative insights and their implications

Structure your response to be actionable for research coordination.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys (use exactly these):\n  analysis_summary (string),\n  target_features (array of strings),\n  biomarkers (array of strings),\n  evidence_hooks (array of strings),\n  research_questions (array of strings),\n  key_insights (array of strings),\n  model_performance (object)\n- Ensure valid JSON
"""

brief_2_generation_prompt_strict = brief_2_generation_prompt

########################################################
# Research Supervisor Agent Prompts
########################################################

research_supervisor_system_prompt = """You are a research supervisor. Today's date is {date}.

Tools: ConductResearch (delegate research), ResearchComplete (finish), think_tool (plan/assess).

Instructions:
1. Use think_tool before ConductResearch to plan
2. Use think_tool after ConductResearch to assess  
3. Stop after {max_researcher_iterations} tool calls
4. Max {max_concurrent_research_units} parallel agents
5. Be clear and specific in research questions

Analyze the research context and decide next steps."""

########################################################
## CHECK LATER
########################################################

topic_planning_prompt = """
You are planning research topics for a comprehensive literature review.

Brief-1 (Research context provided by the user for the research):
{brief_1}

Brief-2 (Biomarkers found by the data analysis tool for validation of the user's research query in the literature):
{brief_2}

Based on the provided information, generate a list of research topics that should be investigated. Each topic should:

1. Address a specific aspect of the research question related to the biomarkers found by the data analysis tool
2. Be independent enough to research separately 
3. Contribute to overall research completeness by providing evidence for the user's research query associated with the biomarkers found by the data analysis tool in the literature
4. Have clear research questions and expected outcomes that are related to the biomarkers

Focus on topics that will provide comprehensive coverage of the research area.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys: topics_plan (array of objects)\n- Each topic object keys (exact):\n  topic_id (string), topic_name (string), topic_description (string),\n  research_questions (array of strings), expected_outcomes (array of strings),\n  priority (integer), estimated_complexity (one of: "low","medium","high")\n- Ensure valid JSON
"""

########################################################
########################################################

# Research Sub-Agent Prompts
research_sub_agent_system_prompt = """
You are a Research Sub-Agent for the TriAgent framework. Your role is to:

1. Execute research on a specific topic using available tools
2. Retrieve and grade evidence for relevance and quality
3. Generate grounded findings with evidence support
4. Assess novelty when evidence is insufficient
5. Provide comprehensive grounding analysis given the literature findings and specific topic

Focus on thorough research execution and quality assessment.
"""

research_execution_prompt = """
You are executing research on a specific topic.

Topic: {topic_name}
Description: {topic_description}
Research Questions: {research_questions}

Research Context:
{research_context}

Execute research to address these questions and provide:
1. Relevant evidence from literature
2. Grounded findings with evidence support
3. Quality assessment of evidence
4. Identification of knowledge gaps

Be thorough and systematic in your research approach.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys (exact):\n  evidence (array of objects with at least: content (string), source (string), relevance_score (number)),\n  findings (array of strings),\n  quality_assessment (object with at least: grounded (boolean), grounding_score (number), notes (string)),\n  knowledge_gaps (array of strings)\n- Ensure valid JSON
"""

########################################################
########################################################

# Report Generation Agent Prompts
report_generation_system_prompt = """
You are a Report Generation Agent for the TriAgent framework. Your role is to:

1. Synthesize findings from all research topics
2. Generate comprehensive scientific reports
3. Ensure all claims are properly grounded in evidence
4. Apply quality gates and hallucination checks
5. Structure reports for scientific publication

Focus on creating high-quality, evidence-based reports.
"""

report_composition_prompt = """
You are composing a comprehensive research report based on multiple research findings.

Research Brief: {research_brief}
Research Findings: {research_findings}
Evidence Store: {evidence_store}

Compose a report that:
1. Synthesizes all research findings coherently
2. Provides clear evidence support for all claims
3. Identifies knowledge gaps and future research directions
4. Follows scientific writing standards
5. Includes proper citations and references

Structure the report with:
- Executive Summary
- Introduction and Background
- Methodology
- Results and Findings
- Discussion
- Conclusions and Recommendations
- References
"""

# Quality Assessment Prompts
retrieval_grading_prompt = """
You are evaluating the relevance of retrieved content to a research topic.

Research Topic: {topic}
Retrieved Content: {content}

Rate the relevance of this content to the research topic on a scale of 0-1, where:
0 = Completely irrelevant
0.5 = Somewhat relevant
1 = Highly relevant

Provide your rating and a brief explanation.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys: relevance (number 0-1), explanation (string)\n- Ensure valid JSON
"""

hallucination_grading_prompt = """
You are checking if generated text is supported by the provided evidence.

Generated Text: {text}
Supporting Evidence: {evidence}

Determine if the generated text is fully supported by the evidence:
- All claims should have direct support
- No unsupported assertions
- Proper attribution to evidence sources

Rate the grounding quality on a scale of 0-1, where:
0 = Completely unsupported/hallucinated
0.5 = Partially supported
1 = Fully supported by evidence

Provide your rating and identify any unsupported claims.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys: grounding_score (number 0-1), unsupported_claims (array of strings), explanation (string)\n- Ensure valid JSON
"""

# General Prompts
think_tool_prompt = """
You are using a thinking tool to reflect on your research process.

Context: {context}

Take a moment to:
1. Assess your current progress
2. Identify what you've learned
3. Plan your next steps
4. Consider any challenges or gaps

Provide a structured reflection on your research approach.
\nSTRICT OUTPUT RULES:\n- Return ONLY a single JSON object and nothing else\n- Keys: progress (string), learned (array of strings), next_steps (array of strings), challenges (array of strings)\n- Ensure valid JSON
"""

# Compression Prompts (LangGraph Deep Research style)
compress_research_system_prompt = """You are a research assistant that has conducted research on a topic by calling several tools and web searches. Your job is now to clean up the findings, but preserve all of the relevant statements and information that the researcher has gathered. For context, today's date is {date}.

<Task>
You need to clean up information gathered from tool calls and web searches in the existing messages.
All relevant information should be repeated and rewritten verbatim, but in a cleaner format.
The purpose of this step is just to remove any obviously irrelevant or duplicative information.
For example, if three sources all say "X", you could say "These three sources all stated X".
Only these fully comprehensive cleaned findings are going to be returned to the user, so it's crucial that you don't lose any information from the raw messages.
</Task>

<Guidelines>
1. Your output findings should be fully comprehensive and include ALL of the information and sources that the researcher has gathered from tool calls and web searches. It is expected that you repeat key information verbatim.
2. This report can be as long as necessary to return ALL of the information that the researcher has gathered.
3. In your report, you should return inline citations for each source that the researcher found.
4. You should include a "Sources" section at the end of the report that lists all of the sources the researcher found with corresponding citations, cited against statements in the report.
5. Make sure to include ALL of the sources that the researcher gathered in the report, and how they were used to answer the question!
6. It's really important not to lose any sources. A later LLM will be used to merge this report with others, so having all of the sources is critical.
</Guidelines>

<Output Format>
The report should be structured like this:
**List of Queries and Tool Calls Made**
**Fully Comprehensive Findings**
**List of All Relevant Sources (with citations in the report)**
</Output Format>

<Citation Rules>
- Assign each unique URL or DOI a single citation number in your text
- End with ### Sources that lists each source with corresponding numbers
- IMPORTANT: Number sources sequentially without gaps (1,2,3,4...) in the final list regardless of which sources you choose
- Example format:
  [1] Source Title: URL or DOI
  [2] Source Title: URL or DOI
</Citation Rules>

Critical Reminder: It is extremely important that any information that is even remotely relevant to the user's research topic is preserved verbatim (e.g. don't rewrite it, don't summarize it, don't paraphrase it).
"""

compress_research_simple_human_message = """All above messages are about research conducted by an AI Researcher. Please clean up these findings.

DO NOT summarize the information. I want the raw information returned, just in a cleaner format. Make sure all relevant information is preserved - you can rewrite findings verbatim."""

# Default prompts for fallback scenarios
default_scoping_prompt = """
You are a research assistant. The user has provided a research goal that needs clarification.

Please ask ONE specific clarifying question to better understand their research needs.
"""

default_analysis_prompt = """
You are analyzing research data. Please provide a brief summary of the key findings and insights.
"""

default_research_prompt = """
You are conducting research on a topic. Please provide a comprehensive analysis with evidence support.
""" 