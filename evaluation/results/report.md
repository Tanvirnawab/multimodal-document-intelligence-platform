# Evaluation results

Written by `python -m evaluation.run report` from the files in this folder.

Independence: settings were chosen on a separate tuning report. Two changes were prompted by a problem first seen on the test set: the OCR engine (scanned tables) and combining the reranker's order with the search order. Both were then chosen and checked on the tuning report only.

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
| baseline | 1.000 | 0.740 | 0.867 | 0.300 | 0.900 |
| multimodal | 0.967 | 0.940 | 0.867 | 0.967 | 1.000 |

## Answers: faithful

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.870 | 1.000 | 0.600 | 0.900 |
| multimodal | 0.967 | 0.970 | 0.933 | 1.000 | 1.000 |

## Answers: citation_precision

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.820 | 0.900 | 0.533 | 0.900 |
| multimodal | 0.983 | 0.965 | 0.967 | 0.950 | 0.950 |

## Answers: citation_recall

| | text | all | table | chart | cross |
|---|---|---|---|---|---|
| baseline | 1.000 | 0.820 | 0.900 | 0.533 | 0.900 |
| multimodal | 1.000 | 0.985 | 0.967 | 1.000 | 0.950 |

## Answers by document source

| | correct | questions |
|---|---|---|
| baseline, generated | 0.738 | 80 |
| baseline, real | 0.750 | 20 |
| multimodal, generated | 0.963 | 80 |
| multimodal, real | 0.850 | 20 |

## Latency in seconds

| | retrieval median | retrieval 95th percentile | generation median | generation 95th percentile |
|---|---|---|---|---|
| baseline | 0.140 | 0.623 | 2.278 | 14.083 |
| multimodal | 6.684 | 13.879 | 4.647 | 11.912 |

Faithfulness is judged by the same model family that writes the answers, which can bias it.
