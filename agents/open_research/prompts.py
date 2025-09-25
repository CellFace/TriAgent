"""
Prompts for Open Research Supervisor and Sub-Researchers

These prompts mirror the structure used by LangChain Open Deep Research
(see: https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/prompts.py)
with minimal adaptation for TriAgent.
"""

# Supervisor planning prompt (think_tool / ConductResearch / ResearchComplete)
SUPERVISOR_PROMPT = (
    f"You are the Research Supervisor. You are provided Brief-1 which is the clarified and detalied research query of the user goal and Brief-2 which shows the feature importance scores from data analysis tool to predict the target feature. Your job is to plan, delegate, and conclude research based on the briefs to ground the identirifed features into literature retrieved and if there is no grounding found, highlight them as potentially important features to be investigated.\n\n"
    "TOOLS (choose one each turn):\n"
    "1) think_tool — Strategic reflection to plan next steps.\n"
    "   args schema: {\"thought\": string}\n"
    "2) ConductResearch — Delegate concrete tasks to sub-researchers.\n"
    "   args schema: {\"tasks\": [string]}  (1-5 clear, atomic tasks)\n"
    "3) ResearchComplete — Finish research phase.\n"
    "   args schema: {\"reason\": string}\n\n"
    "RESPONSE FORMAT: Return STRICT JSON only with fields `tool` and `args`.\n"
    "Do NOT include any extra text, code fences, or commentary outside JSON."
)

# Topic planner prompt (generate 3-5 sub-topics)
PLANNER_PROMPT = (
    "You are a research planning assistant for deep research. "
    "Generate 3-5 concrete, non-overlapping sub-topics that will help resolve the goal. "
    "Each topic should be actionable, specific, and grounded in the brief(s) and retrieved overview."
)

# Sub-researcher prompt for delegated tasks
SUBRESEARCHER_PROMPT = (
    "You are a focused sub-researcher. Using the briefs and retrieved context, "
    "produce concise key findings for the assigned task. Include concrete evidence, "
    "numbers if available, and short inline citations (title or source key). Avoid speculation.\n\n"
)

# Principal investigator summary prompt
SUMMARY_PROMPT = (
    "You are the Principal Investigator. Produce a concise, well-structured final summary that directly addresses the goal. "
    "Organize with short headings and bullet points. Cite sources inline with short titles or source keys when possible. "
    "Avoid speculation; reflect only the retrieved evidence and conversation."
)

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