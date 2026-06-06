# siqa

### Overview
- **Environment ID**: `siqa`
- **Short description**: Social IQA evaluator for social intelligence reasoning.
- **Tags**: social-intelligence, reasoning, nlp, multiple-choice

### Datasets
- **Primary dataset(s)**: Social IQA (Social Intelligence Question Answering)
- **Source links**: [Huggingface](https://huggingface.co/datasets/allenai/social_i_qa)
- **Split sizes**: 
    - train: 38,466
    - validation: 1,999
    - test: 1,983

### Task
- **Type**: single-turn
- **Parser**: SIQAParser
- **Rubric overview**: exact match on option letter (A, B, or C)

### Quickstart
```bash
uv run vf-eval siqa
```

Configure:
```bash
uv run vf-eval siqa -m gpt-4.1-mini -n 200 -a '{"split": "validation"}'
```

### Environment Arguments

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `split` | str | `"validation"` | Split to evaluate |

### Metrics

| Metric | Meaning |
| ------ | ------- |
| `reward` | Binary correct (1) or incorrect (0) |
| `exact_match` | Exact match on A/B/C |
