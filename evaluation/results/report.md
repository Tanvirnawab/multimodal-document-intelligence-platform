# Evaluation results

Written by `python -m evaluation.run report` from the files in this folder.

Independence: settings were chosen on a separate tuning report. Two changes were prompted by a problem first seen on the test set: the OCR engine (scanned tables) and combining the reranker's order with the search order. Both were then chosen and checked on the tuning report only. After a first full run (platform 94%, baseline 74% correct), two more problems seen on the test set were fixed: margins shown as 0.16 instead of 16%, and a scorer that rejected -0.68% when the rounded reference was -0.7%. The answers below are from a second full run, so they are not a fully independent test of the margin fix.

## Extraction

| | ocr_pages | cer | wer | tables | cell_precision | cell_recall | cell_f1 |
|---|---|---|---|---|---|---|---|
| value | 2 | 0.000 | 0.000 | 12 | 1.000 | 1.000 | 1.000 |

## Retrieval: recall@1

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 0.633 | 0.325 | 0.300 | 0.100 | 0.150 |
| multimodal without reranker | 0.633 | 0.735 | 0.800 | 0.867 | 0.450 |
| multimodal | 1.000 | 0.860 | 0.833 | 0.900 | 0.400 |

## Retrieval: recall@3

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.570 | 0.500 | 0.267 | 0.400 |
| multimodal without reranker | 0.967 | 0.920 | 0.933 | 1.000 | 0.500 |
| multimodal | 1.000 | 0.925 | 0.933 | 1.000 | 0.450 |

## Retrieval: recall@8

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.955 | 1.000 | 0.867 | 0.950 |
| multimodal without reranker | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multimodal | 1.000 | 0.985 | 0.967 | 1.000 | 0.950 |

## Retrieval: precision@3

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 0.356 | 0.210 | 0.167 | 0.089 | 0.267 |
| multimodal without reranker | 0.344 | 0.337 | 0.322 | 0.333 | 0.367 |
| multimodal | 0.400 | 0.347 | 0.311 | 0.333 | 0.333 |

## Retrieval: mrr

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 0.817 | 0.535 | 0.516 | 0.295 | 0.465 |
| multimodal without reranker | 0.775 | 0.865 | 0.879 | 0.911 | 0.950 |
| multimodal | 1.000 | 0.933 | 0.886 | 0.939 | 0.858 |

## Retrieval: median seconds

| | all |
|---|---|
| baseline | 0.084 |
| multimodal without reranker | 0.467 |
| multimodal | 5.792 |

Answer results cover 100 questions answered by both systems with gemini-3.5-flash-lite.

## Answers: correct

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.770 | 0.900 | 0.367 | 0.900 |
| multimodal | 1.000 | 0.990 | 0.967 | 1.000 | 1.000 |

## Answers: faithful

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.860 | 1.000 | 0.567 | 0.900 |
| multimodal | 1.000 | 0.980 | 0.933 | 1.000 | 1.000 |

## Answers: citation_precision

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.820 | 0.900 | 0.533 | 0.900 |
| multimodal | 1.000 | 0.975 | 0.967 | 0.967 | 0.950 |

## Answers: citation_recall

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.820 | 0.900 | 0.533 | 0.900 |
| multimodal | 1.000 | 0.985 | 0.967 | 1.000 | 0.950 |

## Answers by document source

| | correct | questions |
|---|---|---|
| baseline, generated | 0.762 | 80 |
| baseline, real | 0.800 | 20 |
| multimodal, generated | 1.000 | 80 |
| multimodal, real | 0.950 | 20 |

## Latency in seconds

| | retrieval median | retrieval 95th percentile | generation median | generation 95th percentile |
|---|---|---|---|---|
| baseline | 0.058 | 0.367 | 2.185 | 7.283 |
| multimodal | 3.262 | 11.672 | 5.956 | 19.922 |

Faithfulness is judged by the same model family that writes the answers, which can bias it.
