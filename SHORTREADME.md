Polyprobe is a research library for training and evaluating lightweight binary-classification probes over representations within language-model attention heads. While many prior probing studies have been implemented as task-specific experiments, Polyprobe provides reusable infrastructure for:

- efficient training of independent probes across hundreds of attention heads;
- memory-mapped activation storage and GPU-aware batching;
- head ranking and model selection; 
- evaluation and interactive inference.

The details of individual experiments, on the other hand, are specified via a number of swappable abstractions that can either be selected from what the library already has to offer or registered at runtime:

- the architecture of the language model being investigated; 
- the features to learn;
- the source of the training data;
- the definition of positive and negative examples;
- the vector representations to probe; 
- the type of probe to use; 
- the metric to use to select probe results; 
- optionally, how probe results are pooled.

I am currently using Polyprobe to investigate how grammatical dependencies are represented and processed by language models. On held-out English Web Treebank data, pooled Qwen3-4B probes reached 82.28% average precision for subject-before-head dependencies and 83.57% for head-before-object dependencies against positive prevalences of 0.49% and 0.29% respectively. The probes can be tested against user-entered sentences via a simple analysis console:

```text
The dog saw the cat

nsubj:  dog (3: 7) ->  saw (7: 11) (strictest met threshold: 25%)
obj:  cat (15: 19) ->  saw (7: 11) (strictest met threshold: 15%)
```

For more information, please see the [main documentation on GitHub](https://github.com/richardpaulhudson/polyprobe).