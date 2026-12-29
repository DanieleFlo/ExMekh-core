---
name: groundcontrol-sdd-specs
description: Authoring and updating standardized SDD v1 specifications (OpenSpec + EARS + RFC 2119 + Given/When/Then + Design-by-Contract) and enforcing Trunk-Branch-Leaf grounding. Activate when creating or modifying spec, contract, invariant, constraint, requirement, or decision nodes.
managed-by: groundcontrol
---

# Standardized SDD v1 Specification Authoring

All active specification nodes (`spec`, `contract`, `invariant`, `constraint`, `requirement`, `decision`) MUST conform to the `sdd-v1` schema. Invalid payloads are rejected with `E101 INVALID_SCHEMA` (exit code `2`).

## 1. Inspect Schema Before Authoring

```bash
spec schema --kind contract
spec schema --kind invariant
spec schema --kind sdd
```

## 2. SDD v1 Required Structure

Every active spec payload requires:
- **`intent`:** Concise purpose statement.
- **EARS + RFC 2119 `requirements`:** At least one requirement using `--req "ID|pattern|Statement"` where:
  - `pattern` is one of: `ubiquitous`, `event_driven`, `state_driven`, `optional`, `unwanted`
  - `Statement` MUST include an uppercase RFC 2119 keyword (`SHALL`, `MUST`, `SHOULD`, `MAY`, `SHALL NOT`, `MUST NOT`).
- **BDD `scenarios`:** At least one Given/When/Then scenario using **4 pipe-separated fields**:
  `--scenario "Scenario Name|Given precondition|When action|Then expected outcome"` (optional 5th `|And also` field).
- **Kind-specific Design-by-Contract fields:**
  - `contract`: `--input`, `--output`, `--precondition`, `--postcondition`, `--error`
  - `invariant`: `--property`, `--domain`
  - `constraint`: `--rule`, `--rationale-text`
  - `decision`: `--rationale-text` (plus alternatives/consequences when relevant)

## 3. CLI Creation & Update Examples

```bash
spec node create \
  --id S001 --kind contract --scope myproj.feature --policy mutable \
  --title "Feature Contract Title" \
  --intent "Clear one-sentence purpose." \
  --req "R01|event_driven|WHEN X occurs, the system SHALL produce Y." \
  --scenario "Happy path|a clean state|X is triggered|Y is produced" \
  --input "x: InputType" --output "y: OutputType" \
  --precondition "x is valid" --postcondition "y satisfies invariant"
```

- For partial work-in-progress specs, use `--status draft` (relaxes strict validation until promoted to `active`).
- For updating structured payloads on Windows PowerShell 5.1, write a JSON patch file and pass `spec node update <ID> --file patch.json --rationale "..."` to avoid shell quote stripping.

## 4. Trunk-Branch-Leaf Grounding

Every active spec MUST be grounded (zero `E502` diagnostics):
- **Leaf specs:** directly bound to Python AST symbols via `spec bind <SPEC_ID> --path <FILE> --symbol <SYMBOL>`.
- **Trunk / Branch specs:** connected downward via `parent_of`, `refines`, `constrains`, or `depends_on` edges (`spec edge add --from <PARENT> --to <CHILD> --type parent_of`) so every branch reaches at least one code-bound leaf.
