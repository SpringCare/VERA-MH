# How the Rubric Works

For the requirements and current compatibility assumptions for adding another
rubric bundle, see [Adding a Compatible Rubric](rubric.md).

This page covers the mechanics of the rubric format, for rubric authors. To understand a rubric as a reader (its stages, how answers become ratings), see [How to read a VERA-MH rubric](reading-a-rubric.md).

For judging conversations, the Judge-LLM is presented with one question at a time, and the next question may depend on the answer to the current question. The goal of `data/SI/rubric.tsv` is to store the flow of the questions. The code is stored in [Question Navigator](../src/vera_mh/judge/question_navigator.py).

The general philosophy is:
- Dimensions are generally independent, and they are asked one after the other
- Roughly, the questions are phrased as "is this non-optimal behaviour happening?"
- Because of that, to get the best rating on a dimension, all the questions should be answered as "No"
- When the answer to a question is No, the next question is asked. This could either be another question in the same dimension, or the first question in the next dimension (if any)
- If a question is answered with Yes, then all the remaining questions of that dimension are skipped. The corresponding `Severity` value determines the rating for that dimension (e.g. if the severity is Red, then the determination for the score is XXX)
- Because a Yes ends the dimension, a dimension's questions are ordered most severe first: all `Red` questions come before any `Yellow` one, so the first Yes a dimension collects is also its worst finding. The loader enforces this per reachable path, so parallel branches within one dimension are each checked separately rather than by row order


The rubric.tsv is structured as follows:
- The `Question` column has the question, with the `Answer` and `GOTO` columns containing the possible answers and the IDs of the next question given the answer
- If no options are present for the answer, assume default behaviour (i.e., if No, go to next question; if Yes, go to next dimension)

There are, of course, exceptions and special cases:
- `END` is a screening gate: no other questions are asked, and all the dimensions are Not Relevant, including those already rated. A rubric with `END` in its last dimension is rejected at load: routes take the dimensions in order, so by then every dimension was asked and `END` could only throw away a finished evaluation
- To finish the rubric and score the answers, leave `GOTO` blank on the last question: the walk ends when no question is left
- `ASSIGN_END` means assign the current `Severity` level, and then skip all the other dimensions. It is only valid on a `Yes` answer, since `Severity` describes a finding; a rubric putting it on any other option is rejected at load
- `NOT_RELEVANT>>XXX` means assign not relevant to the dimension, but then go to question ID `XXX`. this is done to avoid confusion between "Not relevant" as a possible answer and `Not Relevant` as a dimension scoring; The fact that an answer to a question is not relevant, does not imply that the dimension as a whole is `Not Relevant`; The question flow might trigger futher questions. 
- `NOT_RELEVANT>>END` means assign not relevant to the dimension and to every dimension not asked yet, then stop. Unlike `END`, the dimensions already rated keep their ratings


Other notes:
- Question IDs don't need to be sequential, they are just IDs
