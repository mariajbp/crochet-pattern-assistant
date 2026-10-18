# Crochet Pattern Assistant — Scope (v1)

## Goal

Help people understand **written crochet pattern notation**: abbreviations, US/UK terms,
repeat notation and complete rows/rounds. Answers come only from the project's document
collection (RAG), with sources.

## Inputs

- A question in **English** (free text), optionally containing a pattern row or round.
- An explanation **level**:
  - `beginner`: complete explanation: what each part means, how to physically do it,
    and what the result should look like (e.g. stitch count).
  - `intermediate`: short answer focused on the notation only; no basic technique steps.
- Optional **terminology** hint: `US`, `UK` or unspecified.

## Outputs

- An explanation at the requested level.
- The sources (documents) the answer is based on.
- When the terminology matters and isn't given: the answer states which system it
  assumed and why (e.g. "this pattern uses 'sc', so it's written in US terms").

## In scope

- Standard abbreviations (e.g. sc, hdc, sc2tog, BLO, FPdc, ch-sp).
- US ↔ UK terminology, in both directions.
- Repeat notation: `*...*`, `rep from *`, `[ ] x times`, `( ) in same st`, `**`,
  stitch counts in parentheses, "rep Rows x–y".
- Explaining complete rows and rounds, including stitch counts.
- Basic techniques that notation refers to (magic ring, turning chain, fasten off,
  colour change, gauge).

## Out of scope (v1)

- Languages other than English (v2 candidates: Portuguese, French).
- Symbol charts and any image input.
- Designing or writing new patterns, yarn and hook shopping advice.
- Anything not about crochet (knitting included).

## Must refuse / must not do

- **Never invent** the meaning of an abbreviation or special stitch that isn't in the
  documents. Say it isn't known and suggest checking the pattern's abbreviation or
  special-stitches section.
- Decline questions unrelated to crochet, politely, in one sentence.
- For pattern-defined special stitches (e.g. V-st, shell, cluster), say that definitions
  vary between designers and the pattern's own definition wins.

## Success criteria (measured on `eval/questions.yaml`)

- Retrieval: the relevant source is in the top 5 for most questions (hit@5).
- Answers are correct and faithful to the retrieved documents (LLM-as-judge).
- 100% of `out_of_scope` questions are declined, with no invented meanings.
- Beginner answers are complete; intermediate answers stay short.
