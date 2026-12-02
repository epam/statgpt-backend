# Spec Delta

## ADDED Requirements

### Requirement: Messages to Deep Research are not enriched
The agent SHALL NOT change the user's query: beyond resolving references and answering Deep Research's questions from context, it SHALL NOT add topics, scope, sources, output fields or instructions, nor expand a short question. Enrichment SHALL stay in Deep Research, which extends the request in its plan and has evals for it; otherwise the request is extended in two places, both needing tuning to fix one plan.

#### Scenario: Broad analysis request
- **WHEN** the user turns Deep Research on and writes "please perform analysis of China economic development in 2024"
- **THEN** the start tool's query asks for an analysis of China's economic development in 2024 and names no topics, industries, sources or instructions that the user did not name, such as an instruction to distinguish facts from forecasts

#### Scenario: Latest value request
- **WHEN** the user turns Deep Research on and writes "Give me the latest data for inflation in Brazil"
- **THEN** the start tool's query asks for the latest inflation data for Brazil and does not add what to report, such as the indicator definition, the source, or whether the observation is historical or a forecast

#### Scenario: Answer to a clarifying question
- **WHEN** Deep Research asks which period to cover and the user answers "2020 to 2024"
- **THEN** the resume message gives the period 2020 to 2024 and adds no other scope or instructions

## MODIFIED Requirements

### Requirement: Messages to Deep Research use the conversation context
Deep Research sees only the research question and the messages the agent sends it, not the chat. The agent SHALL therefore make the research question and every resume message self-contained: it SHALL resolve the user's references to the conversation, including turns from before Deep Research mode was turned on, into concrete details. Resolving a reference SHALL replace only the reference and add nothing else. When a reference could mean more than one thing, the agent SHALL ask the user instead of guessing.

#### Scenario: Plan change refers to an earlier answer
- **WHEN** the user asked about a publication before turning Deep Research on, the agent named it "Global Outlook 2026", and, with a plan awaiting approval, the user writes "add the publication I asked about to the list"
- **THEN** the agent calls the resume tool with a message that names "Global Outlook 2026", not "the publication I asked about"

#### Scenario: Research question refers to an earlier answer
- **WHEN** the agent described an indicator in a normal turn, and the user turns Deep Research on and writes "research what drives that indicator"
- **THEN** the research question the agent sends to Deep Research names the indicator and asks only what drives it

#### Scenario: Ambiguous reference
- **WHEN** two publications were discussed earlier and the user writes "add the publication I asked about"
- **THEN** the agent asks the user which publication they mean and does not call the resume tool
