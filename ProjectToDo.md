# Tasks per person:
**Ian**
- ~~Set up dataset~~
- ~~Create dataloader~~
- ~~Create tokenizer~~
- ~~Integrate everything (except corruption methods) into training script~~
    - ~~Model~~
    - ~~Data~~
    - ~~Tokenization~~
- Project management
- ~~Create discrete gaussian corruption method~~
- ~~Train baseline models (Gaussian corrupt)~~

**Aahad**
- ~~get model working~~
- ~~Create testing script:~~
    - ~~Test model's accuracy on held-out test data set partition~~
        - I recommend computing this as a form of edit distance between sequences as follows:
            - Wrong note attribute (ie. it puts a duration token where it should put a pitch token) -> large penalty
            - Correct attribute, but wrong token -> penalty proportional to error magnitude (ie. if the correct duration is 0.02, but it puts 0.04 then the penalty is small. But if it puts duration 1.5, then the penalty is large)
 - Get a loss function version of test-disance results
 - ~~Save confusion matrix version of test results data~~
 - ~~Setup WandB~~
 - ~~Train baseline model (Uniform corrupt)~~

**Peter**
- Create corruption method
    - At least one other method: either ~~uniform token~~ recipricol log_2 replacement (per attribute type) or some other music-theory informed methods if you have other ideas.
    - ~~Corruption methods should take a value between 0 and 1 per item in the batch as input and use that to determine the amount of corruption to be applied (ie. 1.0 = all tokens masked).~~
- Add to testing script:
    - Some music theory-based evaluation metrics for tonal coherence and/or scale adherence + note duration and syncopation distributions would be great
    - Train baseline model (Hamony corrupt)

**Soham**
- Create text-data augmentation(s)
    - Function to pitch-shift all notes in input sequence up/down an octave
    - Function to speed up/slow down sequence by increasing duration and time-shift of all notes by some percentage.
- Create corruption method
    - Masking/absorbing-state corruption
        - Corruption methods should take a value between 0 and 1 per item in the batch as input and use that to determine the amount of corruption to be applied (ie. 1.0 = all tokens masked).
  - Train baseline model (Masked corrupt) (pass prediction mask to model)

# Joint tasks:
- Train models
- Test models
- Write final report


