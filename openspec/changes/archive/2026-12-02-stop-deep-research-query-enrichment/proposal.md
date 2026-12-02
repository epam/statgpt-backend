# Proposal

## Why

When a Deep Research session starts, the mediating Supreme Agent rewrites the user's question into a longer research query before it calls the start tool. It adds topics, industry implications, preferred sources and instructions that the user never asked for. Deep Research then takes that query as the user's question, so its plan, and the report built from it, cover far more than the user asked for, and they differ from run to run. Two reported cases, both new chats with a single message, so the additions did not come from the conversation (from the `[DEBUG] Deep Research mediation run 1` stages of exported chats):

- "please perform analysis of <country> economic development in 2024" was sent as a query that listed growth, inflation, domestic demand, trade, the property market, the labour market, policy, the financial sector, debt, risks and the implications for one industry. It also named the sources to use and asked to "clearly distinguish facts pertaining to 2024 from subsequent forecasts or commentary". The user asked about 2024 only, so the last instruction pulls forecasts into the research that nobody asked for. Two runs produced two different queries, and the plan shown to the user started with that query.
- "Give me the latest data for inflation in <country>" was sent as "Retrieve the latest available inflation data for <country>, including the precise indicator definition, value, factual observation period, source dataset or publication, and whether the observation is historical or a forecast". The added ending made Deep Research look for the last data point of the series, which is a forecast, instead of the latest actual value. Sending the user's question to Deep Research directly gave the expected plan. Because of this, a fix to Deep Research's preparation step had no effect through StatGPT.

Deep Research already extends the user's request where it should: in its plan, which is broader than the query, and Deep Research's evals check how far it goes. When StatGPT enriches the query too, the request is extended in two places, StatGPT's mediation prompt and Deep Research's planning, and both have to be tuned to fix one plan. Enrichment belongs to Deep Research only (single responsibility).

## What Changes

- The mediation prompt (`deepResearchSection`) will tell the agent to **add nothing to the user's request**: no topics, scope, sources, output fields or instructions. The only change to the user's words is to substitute details from the conversation context for the user's references to it, which the existing "self-contained" rule requires. The prompt also says why: Deep Research extends the request in its own plan.
- The start tool's `query` argument description asks for the user's question unchanged apart from resolved references. The resume tool's `message` argument description asks for the user's answer, approval or requested change in the user's own words, without repeating Deep Research's own query or plan.
- The current permission "You may rephrase or combine the user's input" is removed. When it answers Deep Research's clarifying questions, the agent may still take the answers from the conversation context, but it adds nothing else.
- The `deep-research` spec gets a requirement that StatGPT does not enrich the messages it sends to Deep Research, with the single-responsibility reason above.

This is a prompt-only fix, like the earlier mediation fix. No code check compares the query with the user's message. The fix is verified by comparing the user's message with the query that reached Deep Research, on test cases built from the reported chats.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `deep-research`: a new requirement says that the agent passes the research question and resume messages on as the user asked them, without enrichment, and states why. "Messages to Deep Research use the conversation context" says that resolving references is the only change the agent makes to the user's words.

## Impact

- Prompts: `deepResearchSection` in `statgpt/app/default_prompts/assets/supreme_agent.yaml`. The `DeepResearchArgs.query` and `ResumeDeepResearchArgs.message` descriptions in `statgpt/app/chains/deep_research/deep_research_tool.py`.
- Channel config: the start tool's `description` is set per channel, and a channel can override `resumeToolDescription`. A channel whose texts ask the agent to frame or extend the question keeps steering it that way, so those texts must be reviewed on deployed channels. The `deepResearchSection` prompt cannot be overridden by a channel and carries the rule for every channel.
- Tests: `tests/unit/app/chains/test_supreme_agent_prompt.py`.
- Deep Research: no change. How far a request is extended now depends only on Deep Research's planning, which its evals cover, so plan problems are reported and tuned there.
- No API, schema-migration or frontend changes.
