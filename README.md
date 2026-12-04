# CSEN 166 – Term Team Project for Social Impact (TTP4SI)

**Team:** D2<br>
**Challenge:** Dandelion<br>
**Team members:** Prableen Kakar, Priyanka Ganguly, Risha Desai, Oliver Ortiz<br>
**Repository:** https://github.com/SCU-CSEN166/Dandelion2<br>
**Last updated:** 11-28-26

> **How to use this README:** Maintain this single file throughout the project. Complete the Week 5 project plan first, then update the appropriate weekly section before each milestone. Be specific and honest: describe what you attempted, what worked, what did not work, and what evidence supports your conclusions. For every week, document each member's actual contribution. If a task was not completed, explain the blocker and next step. Do not include private or sensitive data in this public README.

## Privacy and limitations

### Data access and privacy
This public repository uses team-created synthetic WhatsApp examples and public datasets. Do not add real Dandelion records, private WhatsApp exports, personal information, API keys, credentials, or restricted grant/application records. Treat transcripts and generated output as potentially sensitive until reviewed.

### Known limitations
- The team does not have Dandelion's real WhatsApp data; synthetic and public test data may not represent its messages, languages, or audio conditions.
- ASR can mishear Kenyan names and places and can format phone numbers inconsistently. Do not use transcripts as ground truth for names, locations, or contact details.
- Anonymization can miss PII. The phone-number patterns cover tested examples, not every possible format.
- Town and county names like Nakuru are kept visible on purpose so staff know where an activity happened. Misspelled names from ASR can still get through.
- Relevance can confuse planned field activities with social plans. The relevance score is not a calibrated probability.
- Extraction may omit details, choose an overly broad category, or return an incorrect count or status. `activity_description` and review flags are aids for a person, not guarantees.
- Duplicate detection was evaluated on a small synthetic holdout; its result does not establish performance on real reports.
- CPU inference is supported but slower; a compatible NVIDIA GPU can speed up model runs. Apple Silicon uses CPU by default because NuExtract crashed on MPS in our smoke test.

## Week 5 — Scope: Project Plan

**Deliverable during Week 6 Lab:** A project plan (write in this README file) describing your problem formulation, proposed approach, each team member's responsibilities, proposed baseline models with Hugging Face links, proposed evaluation metrics, proposed data with links, and goals for each week.

### 1. Problem formulation and social impact
- **Problem:** What specific task are you solving?
  - Dandelion Africa will receive unstructured field reports through WhatsApp in the form of audio (voice notes) and/or text messages. Our goal is to convert these messages into relevant, anonymized, and structured records that can help support the staff and help with their decision-making. 
- **Intended users:** Who would use the system, and for what decisions or activities?
  - Dandelion Africa staff would use the system to review and organize field reports more quickly than manually reviewing all field reports. Primarily, staff would be most involved in verifying records produced to ensure accuracy.
- **Inputs and outputs:** What will the system receive and produce? Give one concrete example.
  - The system will receive WhatsApp data, including text and audio, and it will produce structured records with specific details such as activity type, date, location, participant count, services provided, referrals, and outcomes.
  - Example: "Today we held a reproductive health session in Nakuru with 35 women," and our program would categorize this message as a health/wellbeing activity, include the number of women, and anonymize private PII, where public locations like Nakuru can stay visible. 
- **Success criteria:** What would make the system useful and reliable?
  - This system will be useful only if it can be relied upon to produce accurate results that can be useful to Dandelion staff. This, of course, means every model we implement should be as accurate as possible, such as speech-to-text being properly transcribed, names and other PII being properly anonymized, and relevant/important information being properly identified and extracted. Because model predictions are not guaranteed to be accurate, the system should communicate uncertainty and identify records that may require human review. Dandelion Staff will have the responsibility of verifying information before using it in official reports.
- **Constraints and risks:** [e.g., privacy, missing data, hallucinations, language coverage, human verification]
  - One important constraint we face is that we do not have Dandelion Africa's real WhatsApp data. To address this limitation, we plan to use publicly available datasets from Hugging Face and synthetic WhatsApp conversations we will create which will include a mix of voice/text messages. These datasets may not fully represent Dandelion Africa's real messages, accents, languages, or recording conditions, so ensuring our system can adapt to the true data will be very important.

### 2. Proposed technical approach
- **Pipeline:**
1) Start with exported WhatsApp data (or supplemented with other data sources during testing).

2) Convert audio into text using a speech-to-text model.

3) Anonymize messages, removing personal info such as names and phone numbers using an anonymization model.

4) Classify each message as either relevant or irrelevant, where irrelevant messages such as random chat messages are ignored.

5) Extract specific data from that message, such as activity type or participants.

- **Baseline(s):**

Our current plan is to use pretrained models from Hugging Face and analyze how well they perform on our dataset. From there, we can measure metrics such as F1, recall, precision, and accuracy to determine how well the model is performing on our data.

- **Proposed models/tools:**

`distil-whisper/distil-small.en` (https://huggingface.co/distil-whisper/distil-small.en)
Speech-to-text model that transcribes spoken English into written English (text).

`facebook/bart-large-mnli` (https://huggingface.co/facebook/bart-large-mnli) 
Sort text into categories, including relevant or irrelevant.

`dslim/bert-base-NER` (https://huggingface.co/dslim/bert-base-NER)
Can anonymize messages to remove names, organizations, locations, and other PII. We can also rely on REGEX to anonymize phone numbers in the messages.

`google/flan-t5-base` (https://huggingface.co/google/flan-t5-base)
This model can be used to extract data we want from the messages, such as activity or location.

`sentence-transformers/all-MiniLM-L6-v2` (https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
Can be used to compute the similarity of two messages, which can be used to build a dataset of known questions and their responses.

- **Alternative approach:**

We expect some of these models to perform poorly, as some of the data these models are trained on might not match the messages we will be using. As a result, we plan to potentially fine-tune a smaller model with our known data to try to improve the performance of our system as a whole.

### 3. Proposed data
| Dataset/source | Link or access instructions | Purpose | Size / languages | Privacy or usage considerations |
|---|---|---|---|---|
| Generated WhatsApp Exports | Created by the team with supplemental messages generated from LLM | Testing and measuring the performance of our models with specific edge cases | Our goal is about ~100 messages | Fake data only, so privacy risk is minimal |
| Public WhatsApp Exports | Can be found online, such as on Hugging Face | Can be used to measure performance of our models on a large set of messages | Potentially thousands. Depends on the size of the dataset. | We will only use WhatsApp exports that are publicly available and free for use. |
| Public English accent speech data | Hugging Face/public dataset | Test speech-to-text models with different accents and speakers | Depends on dataset. Potentially hundreds of English phrases | Follow the license on the dataset and ensure it is free for public use. |
| AI-generated paraphrases | Created from existing data | Can increase the amount of data we use when testing our system | Depends on how much variation we have in our initial data, and how much we need to supplement | Review resulting dataset for accuracy and any other privacy concerns. | 

- **Data preparation:** 
Once we have our data, we will need to ensure it has names and locations for our anonymization model, as well as a relevant activity at a location with attending participants. During testing, we can manually label this data to check our system accuracy. 
- **Data limitations:** The dataset we work with in this project will not be the same data as the real Dandelion data, so we will need to be aware of that during development. This is especially important as we need to be aware of different writing styles or background noise in Dandelion Africa that might not be present in our dataset.

### 4. Proposed evaluation
| Metric / test | What it measures | How it will be calculated | Target / success criterion |
|---|---|---|---|
| Recall | Measures how often the system masks the private information that should be removed | TP / (TP + FN), where TP is correctly masked private information and FN is leaked private information | Aim for high recall because missed PII creates a privacy risk. |
| Precision | Measures how much of the masked information should actually be hidden | TP / (TP + FP), where FP is public information that was incorrectly masked | Preserve useful public information while protecting private information. |
| F1 | Balances precision and recall for classification and anonymization | 2 × precision × recall / (precision + recall) | Compare against a simple keyword baseline. |
| Confusion matrix | Shows true positives, false positives, true negatives, and false negatives | Compare predicted and expected labels | Use it to understand the types of mistakes, not just the overall score. |
| Word Error Rate (WER) | Measures word-level transcription errors | (Substitutions + Deletions + Insertions) / Reference word count | Minimize transcription errors |
| Character Error Rate (CER) | Measures character-level transcription errors | (Character substitutions + deletions + insertions) / Reference character count | Minimize spelling and character-level errors |
| ASR inference runtime | Measures computational efficiency | Time required to transcribe the same audio samples | Balance transcription accuracy and computational cost |

- **Evaluation examples:** We will use our synthetic dataset, for which we will know how many anonymizations are needed and what data needs to be extracted. We can run our model on that data and compare the results against the known answer.
- **Human verification:** Either our Data Collection team member or classification and anonymization team member will oversee our test results against the expected answers from our data to determine if any of our classifiers are performing badly.
- **Failure cases to watch:** 
- One problem might be with our speech-to-text transcriber turning names, addresses, or phone numbers into data that will be much harder to be caught by the classifier. For example, a phone number might be transcribed as just a 9-digit number and might be missed by our anonymizer.
- Another problem might be overfitting of our models. This is especially important given that our synthetic data may not actually align perfectly with the real-world data. It will be important that our models are able to adapt to new and different forms of information.

### 5. Team responsibilities
| Member | Primary responsibility | Specific Weekly contribution | Planned next task |
|---|---|---|---|
| Risha Desai | Data collection & analysis | Collect and test data from Hugging Face, Claude/AI, and team-made | Continue building out dataset with realistic data with audio. |
| Priyanka Ganguly | ASR evaluation for audio messages | Compare speech-to-text models on the same accented-English clips using WER/CER, then document accuracy and runtime tradeoffs. | Test additional models on the shared evaluation set and recommend the model for the final pipeline. |
| Prableen Kakar | Classification and anonymization | Evaluate dataset using anonymization and classification models | Experiment with different models on different datasets and sources. |
| Oliver Ortiz | Extraction & Integration | Primary Python implementation, input, and output, and additional work on extraction | Build out complete end-to-end pipeline of work. |

## Week 6 — Build: Working Baseline

**Deliverable during Week 7 Lab:** A runnable baseline, setup/run instructions, and 1–2 example inputs and outputs. Update this section with what worked, what failed, and individual contributions.

### Implementation status
- **What runs end-to-end now?** Currently, we implemented a working end-to-end pipeline using our baseline models. The system accepts WhatsApp text messages and audio recordings, transcribes the audio messages when necessary, anonymizes sensitive information, classifies message relevance, and extracts relevant field information into a structured and organized output.
- **How to run it:**
1) Install ffmpeg: `brew install ffmpeg` (macOS)
2) Clone Repo: `git clone https://github.com/SCU-CSEN166/Dandelion2.git`
3) Navigate into the cloned repository: `cd Dandelion2`
4) Install UV: `pip install uv` or `pip3 install uv`
5) Install the CPU build (works on Mac and machines without CUDA): `uv sync`
6) Run: `uv run main.py` to run the complete end-to-end system. Input data can be changed in `main.py`. Output data is saved in the `output/` folder. These were the Week 6 baseline instructions and have since changed.
7) Or, run individual evaluations
Anonymization: `uv run -m src.evaluation.anonymization data/synthetic_unanonymized.json data/whatsapp_labels.json`
Classification: `uv run -m src.evaluation.classification data/whatsapp_labels.json`
Extraction: `uv run -m src.evaluation.extraction data/whatsapp_labels.json`
Speech-to-text: `uv run -m src.evaluation.transcription`

- **Model(s) and data actually used:**

Models:

- **Speech-to-text:** [Distil-Whisper Small](https://huggingface.co/distil-whisper/distil-small.en)
- **Anonymization:** [BERT NER](https://huggingface.co/dslim/bert-base-NER)
- **Relevance classification:** [BART Large MNLI](https://huggingface.co/facebook/bart-large-mnli)
- **Structured extraction:** [NuExtract 2.0 2B](https://huggingface.co/numind/NuExtract-2.0-2B)
- **Alternative ASR model:** [Whisper Small](https://huggingface.co/openai/whisper-small.en)

  - Originally, we had planned to use `google/flan-t5-base` for extraction; however, we switched to NuExtract, as it can fill a given template, whereas Flan-T5 could extract specific information given, which would be more unreliable for extracting obscure information. We also evaluated Whisper Small as an alternative to Distil-Whisper.

Data:
- `data/WhatsAppExports/export2` is WhatsApp data we created to test data actually from WhatsApp. We then manually labeled that data in `data/whatsapp_labels.json`.
- We also have labeled anonymization data generated with the help of AI and human review to evaluate our anonymization model with fake PII.
- [Nigerian-accented English dataset](https://huggingface.co/datasets/benjaminogbonna/nigerian_accented_english_dataset): Used 10 audio clips with reference transcripts to conduct preliminary ASR evaluation using WER and CER.
- [AfriSpeech-Dialog](https://huggingface.co/datasets/introhealth/afrispeech-dialog): Filtered to Kenya (country = KE), resulting in nine Kenyan conversations in Swahili-accented English. We selected the first 30 seconds of three conversations for qualitative ASR evaluation. These results were saved in two CSV files: [Distil-Whisper results](data/afrispeech_kenya_distilwhisper_results.csv) and [ASR model comparison](data/afrispeech_kenya_model_comparison.csv).

#### Example 1: PII Anonymization

**Input:**

```bash
uv run main.py --message "Grace Wanjiru is handling them. Her number is 0712 345 678 if the clinic needs to reach her."
```

**Output:**

```json
{
  "id": "cli:0",
  "conversation": null,
  "timestamp": null,
  "sender": null,
  "text": "[PERSON] is handling them. Her number is [PHONE] if the clinic needs to reach her.",
  "relevance_score": 0.66,
  "status": "neither",
  "activity_type": "other",
  "location": null,
  "participant_count": null,
  "referrals": null,
  "needs_review": []
}
```

**Expected Behavior:** The system should recognize and mask the person's name as `[PERSON]` and the phone number as `[PHONE]` while preserving the readability of the remaining message. Since this message does not describe a complete field activity, the activity, participant count, and referral fields may remain unspecified or null.

#### Example 2: Structured Information Extraction

**Input:**

```bash
uv run main.py --message "Today we held a family planning out outreach in Nakuru. 31 women attended and 4 were referred to the clinic for follow-up."
```

**Output:**

```json
{
  "id": "cli:0",
  "conversation": null,
  "timestamp": null,
  "sender": null,
  "text": "Today we held a family planning out outreach in [LOCATION]. 31 women attended and 4 were referred to the clinic for follow-up.",
  "relevance_score": 0.943,
  "status": "completed",
  "activity_type": "family planning outreach",
  "location": "[LOCATION]",
  "participant_count": 31,
  "referrals": 4,
  "needs_review": []
}
```

**Expected Behavior:** The system should classify the message as relevant, identify the activity as completed family planning outreach, extract the participant count of 31, and identify four referrals. Under the Week 6 baseline anonymization policy, the location is masked as `[LOCATION]`.

**Baseline Limitation:** Public locations such as Nakuru were unnecessarily anonymized in this version of the pipeline, reducing the usefulness of the extracted records. This limitation was addressed in later iterations.


### Attempts and outcomes
| Attempt / change | Worked? (Yes / Partly / No) | Evidence (output, metric, link) | What we learned / next step |
|---|---|---|---|
| Anonymization on the 20 synthetic records (`data/synthetic_unanonymized.json`) | Partly | TP 51, FP 26, FN 15, Precision 0.6623, Recall 0.7727, F1 0.7133 | Missed lowercase/Swahili names and hid public places too, so will try GLiNER and add a public-places list |
| Trying to do PII anonymization on the 31 message set we have from WhatsApp | Yes | TP 11, FP 4, FN 1, Precision 0.7333, Recall 0.9167, F1 0.8148 | performed decently but one PII section was missed |
| Classifying relevance on 31 already labeled messages | Partly | Accuracy 0.7097, Precision 0.9091, Recall 0.7407, F1 0.8163 | The precision was high, so this is good, but some relevant messages were missed | 
| test Distil-Whisper on our 3 synthetic WhatsApp voice notes | Partly | all 3 transcribed, but some errors like sleep being steep and curve being curb, especially mistakes with slang | compare another Whisper model and test more accented audio |
| test speech-to-text on Kenyan AfriSpeech-Dialog samples | Partly | 3 Kenyan/Swahili-accented convos, first 30 secs of each, Distil-Whisper produced transcripts, saved the comparison in CSV file | can't claim WER yet, reference transcripts cover full conversations and are not aligned to the 30 sec segments |
| Extracting data to json format | Partly | `output/evaluations/extraction.json`. Overall, extraction worked well at extracting details, except it struggled with status (such as if a task is completed, planned, or neither). | We believe this is caused by extraction only extracting data from that specific message and ignoring context from previous messages, which could help the model know if the task is completed or not. |
| Evaluate Distil-Whisper Small on Nigerian-accented English audio | Partly | 10 audio clips; WER = 0.423, CER = 0.203 | Transcription errors were observed in longer recordings and proper names. Further model comparisons and runtime measurements are needed. |


The following results compare baseline anonymization performance on 20 synthetic records and 31 labeled WhatsApp messages. Recall was 0.773 on the synthetic dataset and 0.917 on the WhatsApp dataset. The lower recall on the synthetic dataset may be attributed to more challenging examples, including lowercase and Swahili names.

![Anonymization results](screenshots/anonymization_results.png)

The baseline relevance classifier achieved a precision of 0.909, recall of 0.741, and F1 score of 0.816 on 31 labeled WhatsApp messages. It missed seven relevant messages, four of which described planned activities. This highlighted an inconsistency because our model was instructed to classify future plans as irrelevant, but these messages were labeled as relevant in our evaluation dataset and were therefore counted as false negatives.

![Classification results](screenshots/classification_results.png)


### Individual contributions during that week
| Member | What I personally implemented/tested | Result (worked / partly / failed) | Evidence (commit, PR, experiment) | Blocker / next step |
|---|---|---|---|---|
| Priyanka Ganguly | I evaluated Distil-Whisper Small on 10 Nigerian-accented English audio clips by comparing predicted transcripts against reference transcripts and calculating WER and CER. I also analyzed transcription errors involving accented speech and proper names. | Partly: WER = 0.423 and CER = 0.203. Shorter clips generally performed better, while errors appeared in longer recordings and proper names. The small sample size limits the generalizability of these results. | [ASR & Model Evaluation Notebook](notebooks/priyanka_asr_model_evaluation.ipynb), [Reference transcripts](data/nigerian_accented/ground_truth.json) | Compare alternative Whisper models on identical audio samples, measure inference runtime, and investigate transcription errors involving names, locations, and phone numbers. |
| Risha Desai | I helped create four synthetic WhatsApp conversations. I included completed events, planned events, irrelevant messages, PII, not-completed-details messages, and almost duplicate reports. I exported the WhatsApp chat with audio too. This was then added to the repo and I created `data/whatsapp_labels.json`. This was where the ground truth lay: the 31 labeled messages. The labels included relevance, event status, activity type, location, counts, referrals, PII, event IDs, and if there was a duplicate relationship. I created `data/audio_ground_truth.json`, as well as adding the ground-truth transcripts for the 3 WhatsApp voice notes. Then this labeled dataset was used for model evaluation. I also found AfriSpeech-Dialog to use as another public dataset. I filtered it to only Kenyan or Swahili-accented English. Then picked 3 samples and tested the first 30 seconds. I ran Distil-Whisper on them and then compared Whisper models on the same samples. | Creating the data: worked, Labeling: worked, Anonymization testing: worked great on our WhatsApp set, Relevance testing: partly worked since some of the relevant messages were missed, Audio transcription: partly worked since I observed slang and individual words were incorrectly transcribed | `data/whatsapp_labels.json`, `data/audio_ground_truth.json`, exported WhatsApp data. Also, the two CSV files of the Afrispeech Kenyan/Swahili accented data are in `data/afrispeech_kenya_distilwhisper_results.csv` and `data/afrispeech_kenya_model_comparison.csv`. | Next steps are to add duplicate events and test/evaluate that. I want to test more audio too and try to find different accents. Comparing Distil-Whisper with Whisper Small is important too. I also want to improve the relevance recall since this is significant for Dandelion themselves. Lastly, I want to evaluate extraction on more already labeled messages. | 
| Oliver Ortiz | This week, I focused on building out the pipeline that we will use to run messages and data through. I was provided implementations of many of the models by my teammates, which I then implemented into our stack. I completed the full end-to-end system and was able to test it on some data provided by another teammate. Additionally, I was also responsible for implementing the final extraction model, as that was the final model before output. | Overall, this process was a success as each part of the system came together perfectly. We currently have a complete baseline system which we can evaluate further and find the areas to focus most on improving. | Primarily, my work is in the src/ directory. The primary code my teammates used to teach each model is in `src/evaluation`, and the implementation of each model is in its respective .py file in `src/`. | Next steps for this project are going to be testing out different models and processes for getting an accurate output. In the main end-to-end system, this might mean abstracting some systems to make it easier to quickly test different models and tools. |
| Prableen Kakar | I built the anonymization and relevance steps. Anonymization uses a BERT model (`dslim/bert-base-NER`) to find names, places, and organizations, and regex patterns for phone numbers, national IDs, and emails, and replaces them with tags like `[PERSON]` or `[PHONE]`. Relevance uses a zero-shot model (`facebook/bart-large-mnli`) that scores each message against "a report of completed activities" versus "casual conversation or plans for future activities" (0.5 or higher = relevant). I also wrote the evaluation script (TP/FP/FN/TN, precision, recall, F1) and unit tests, and tested on the 20 synthetic records and the 31 labeled WhatsApp messages. | Anonymization mostly worked on synthetic data: it hid 51 of 66 private items (recall 0.77, precision 0.66, F1 0.71). It missed lowercase/Swahili names like "wanjiru" and hid public places like Baringo County. It worked well on WhatsApp since it hid 11 of 12 private items, including every name and phone number (recall 0.92, precision 0.73, F1 0.81). Relevance kind of worked: 22 of 31 correct (accuracy 0.71, precision 0.91, recall 0.74, F1 0.82). 4 of the 7 missed relevant messages were planned events because the classifier only counts completed activities as relevant but our labeling also count plans. | Commit 6c10379 (original baseline). Code is in `src/anonymize.py`, `src/relevance.py`, `src/evaluation/anonymization.py` and `src/evaluation/classification.py`. Screenshots: `screenshots/anonymization_results.png` and `screenshots/classification_results.png`. | Test GLiNER (knowledgator/gliner-pii-base-v1.0) to catch the lowercase/Swahili names and compare its recall and precision with BERT. Add a reviewed list of public places that should stay visible and not get hidden. Decide with team whether future planned events count as relevant. |


AI Disclosure:
- Overall, used for brainstorming and feedback as we developed this baseline system.
- AI was used to write the code to load in data (such as WhatsApp or other formatted data). AI was also used to integrate independent tests of each into the main pipeline. Also used it for `main.py`.
- `data/synthetic_unanonymized.json` for anonymization test cases, these were AI-assisted synthetic test cases that we had reviewed 
---

## Week 7 — Evaluate: Results Checkpoint

**Deliverable during Week 8 Lab:** Preliminary evaluation results, metrics, development-set details, and 2–3 representative successes or failures. Include what you will improve next.

### Evaluation setup
- **Development data:** We used 31 manually labeled synthetic WhatsApp messages containing relevance, PII, activity status, activity type, location, participant count, referrals, event IDs, and duplicate relationships. For ASR evaluation, we used three synthetic WhatsApp voice notes with reference transcripts, Nigerian-accented English audio clips from Hugging Face, and three Kenyan AfriSpeech-Dialog samples for qualitative testing. Additional Nigerian-accented English validation clips were used for ASR model comparison and fine-tuning experiments.
- **Metrics and rationale:** For anonymization, we used precision, recall, and F1 score. For relevance classification, we used accuracy, precision, recall, and F1 score. For ASR, we used Word Error Rate (WER) and Character Error Rate (CER) to measure transcription accuracy. Anonymization recall is particularly important because missed PII creates privacy risks. Relevance recall is also important because missed relevant messages can result in incomplete field reports. 
- **Comparison:** Week 7 evaluates the Week 6 baseline on the labeled text and audio data. We're testing the updated anonymization and public place setup and are going to compare that on the same labeled WhatsApp set. 

| System / version | Metric 1 | Metric 2 | Notes |
|---|---:|---:|---|
| Speech-to-text baseline | 0.423 WER | 0.203 CER | These results are from `distil-whisper/distil-small.en`. We found that `openai/whisper-small.en` performed better, but took much longer to run |
| Speech-to-text on clearer dataset | 0.138 WER | 0.049 CER | Switched to a clearer dataset, which produced lower WER and CER. The dataset changed, so these scores can't be treated as a direct improvement from model-to-model over the baseline. |
| Extraction baseline | 1.0 F1 Location | 0.40 F1 status | This model performed perfectly at extracting locations; however, it struggled with extracting the status of the activity, which might mean that we need a separate model to extract status |
| Anonymization Baseline | 0.773 Recall | 0.713 F1 | BERT + regex on the 20-record synthetic PII set |
| Updated Anonymization | 0.909 Recall | 0.845 F1 | BERT + GLiNER + reviewed public places, with fewer false positives and false negatives |
| Classification Baseline | 0.909 Precision | 0.816 F1 | Classifying data as relevant or irrelevant also performed okay; however, there is room for improvement by continuing to experiment with different models |
| Anonymization baseline (BERT + regex), synthetic | Recall 0.77 | Precision 0.66 | F1 0.71. 15 of 66 private items were leaked. |
| GLiNER instead of BERT, synthetic | Recall 0.77 | Precision 0.67 | F1 0.72. Same number of words hidden but just different ones. |
| BERT and GLiNER together, synthetic | Recall 0.91 | Precision 0.69 | F1 0.78. Leaks went down from 15 to 6. |
| Distil-Whisper Small vs. Whisper Small (30 validation clips) | Distil WER: 0.289 | Whisper Small WER: 0.259 | Whisper Small achieved lower WER on the same validation samples. |
| Distil-Whisper Small vs. Whisper Small (50 validation clips) | Distil WER: 0.292 | Whisper Small WER: 0.292 | Both models achieved comparable WER. |
| Distil-Whisper Small vs. Whisper Small (100 validation clips) | Distil WER: 0.296 | Whisper Small WER: 0.267 | Whisper Small achieved lower WER on the larger validation sample. |
| **Current: BERT + GLiNER + public places, synthetic** | **Recall 0.91** | **Precision 0.79** | **F1 0.85** |
| Anonymization baseline, WhatsApp | Recall 0.92 | Precision 0.73 | F1 0.81. All 4 safe place names were hidden. |
| **Current: BERT + GLiNER + public places, WhatsApp** | **Recall 0.92** | **Precision 1.00** | **F1 0.96.** Place names like Nakuru aren't hidden now. |
| Relevance baseline (completed only), WhatsApp | Recall 0.74 | Precision 0.91 | F1 0.82, accuracy 0.71. It missed 7 relevant messages, and 4 of them were future planned events. |
| Relevance, future plans count as relevant, WhatsApp | Recall 1.00 | Precision 0.90 | F1 0.95, accuracy 0.90. Looks better but could be better. |
| Whisper Small fine-tuning on Nigerian-accented English | Original WER: 0.321 | Fine-tuned WER: 0.216 | Fine-tuning reduced WER on 100 validation clips by approximately 32.7% relative to the original model. |

![Extraction Data](screenshots/extraction_results.png)


![Week 7 anonymization: GLiNER only](screenshots/week7_anonymization_gliner.png)
GLiNER by itself on the synthetic records. It hid 51 of 66 private items, same as BERT, just different ones.

![Week 7 anonymization: BERT + GLiNER](screenshots/week7_anonymization_bert_gliner.png)
BERT and GLiNER together, before the public places list. Leaks went down from 15 to 6, but precision is still 0.69 because public places get hidden too.

![Week 7 anonymization: BERT + GLiNER + public places](screenshots/week7_anonymization_bert_gliner_public.png)
Anonymization with BERT and GLiNER and the public places list. On the synthetic records, it now hides 60 of 66 private items (which is up from 51!), and on WhatsApp, nothing safe gets hidden anymore.

![Week 7 relevance: planned events counted as relevant](screenshots/week7_relevance_count_plans.png)
This is the relevance result when planned events count as relevant. It found all 27 relevant messages but it also marks a lot of casual words (like 'nice' or 'agree') as relevant. Our data only has 4 irrelevant messages so the score doesn't show this problem.

### Successes, failures, and interpretation
| Example / category | Expected behavior | Actual behavior | Success or failure? | Likely reason |
|---|---|---|---|---|
| Lowercase Swahili message: "ni wanjiru kutoka mau narok" | Hide "wanjiru" and "mau narok" | Baseline missed both. BERT + GLiNER now hides "wanjiru", but still misses "mau narok". | Partly | BERT learned from capitalized English news. GLiNER handles lowercase names better, but neither recognized this place. |
| Date of birth: "DOB 04/11/1998" | Hide the date | Baseline missed it. GLiNER hides it. | Success | BERT has no date of birth category. GLiNER lets us ask for one. |
| Public place: "today's Nakuru outreach was 31 women" | Keep "Nakuru" visible | Baseline hid it as [LOCATION]. Now it stays visible. | Success | The new public places list (Kenya's 47 counties) tells the code which places are safe. |
| Casual chat: "nice", "agree", "y'all think we're gonna get the midterm back soon" | Irrelevant | With plans counted as relevant, these get marked relevant. On 18 unlabeled chat messages, 14 were marked relevant (vs. 6 before). | Failure | The new wording ("about an activity") is so broad it matches almost anything. Our labels only have 4 irrelevant messages, so the score doesn't catch it. |
| "I think 9 am, but I'll double check" | Nothing hidden | GLiNER turns it into "[PERSON]'ll double check" | Failure (minor) | GLiNER sometimes treats "I" as a person. It doesn't leak anything, but it makes the text messier. |
| reviewed public location | keep public location visible while masking private PII | public place stayed visible | success | reviewed public-entity allowlist | 
| msg_012 "just recommend rn, i dont think theyve gone to the clinic yet" | Relevant | Predicted irrelevant | Failure | Fragmented informal wording and missing prior conversation context. |
| Synthetic WhatsApp voice notes | Transcribe spoken words accurately | All three notes were transcribed, but "sleep" became "steep" and "curve" became "curb." | Partly | Slang and individual words may be difficult for the model to recognize. |

- **What improved?** We had anonymization recall improve from 0.773 to 0.909. Anonymization F1 also improved from 0.713 to 0.845. The false negatives dropped, so fewer PII entities were missed. The public-place handling reduced unnecessary masking. 
- **What did not improve?** Relevance classification continued to struggle with informal messages and messages that depended on previous conversation context. The original baseline produced seven false negatives and two false positives. Including planned activities as relevant improved recall but also caused more casual conversations to be incorrectly classified as relevant. Examples of this are msg_004, msg_012, and msg_027. 
- **Next experiment:** We will keep evaluating the updated anonymization setup on the same labeled data and check whether the gains hold across more cases. We will also check relevance-policy consistency and rerun relevance metrics. 

### Individual contributions during that week
| Member | Work completed | Result (worked / partly / failed) | Evidence | Next step |
|---|---|---|---|---|
| Oliver Ortiz | I added the repository to Colab and tested the pipeline on several inputs while continuing to explore model options. | Partly: the Colab runs worked, but the planned data and model comparisons were not completed at this checkpoint. | https://colab.research.google.com/drive/1o1VLE-ld7YXWmWRcteyG6sX7fonIrR-4?usp=sharing | Continue model comparisons and add evidence for changes. |
| Prableen Kakar | I tried three fixes for the problems from Week 6. First, I added GLiNER (`knowledgator/gliner-pii-base-v1.0`), a model made for private information to catch the lowercase names and dates of birth that BERT missed. I also added an option to run BERT and GLiNER together. Second, I added a list of public places (Kenya's 47 counties, Dandelion Africa, Ministry of Health) that should not be hidden by anonymization so we stop hiding useful locations. I built it from a general list, not from our test labels. Lastly, I added an option to count planned events as relevant since 4 of the 7 relevance misses were planned events. I added switches to the evaluation scripts (`--ner` `bert/gliner/both`, `--public-entities`, `--count-plans`) and compared every version on the same data. | What worked was BERT and GLiNER, and public places raised synthetic recall from 0.77 to 0.91 and F1 from 0.71 to 0.85, and WhatsApp precision from 0.73 to 1.00. GLiNER by itself just scored the same as BERT so it kind of worked. Counting plans found every planned event (recall 1.00), but it also marked most of the casual chat as relevant. | Commit 89cd752 (code), commit 88eeca5 (screenshots). Code: `src/anonymize.py` (GlinerNER, CombinedNER), `src/relevance.py` (count_plans), `src/evaluation/anonymization.py`, `src/evaluation/classification.py`, `data/public_entities.json`. Screenshots: `screenshots/week7_anonymization_bert_gliner_public.png`, `screenshots/week7_relevance_count_plans.png` | Label the rest of the 45 chat messages and re-compare the relevance versions. Also, try a higher threshold for the plans version. Also, add regex for record numbers and M-Pesa codes (Kenya's mobile money service). |
| Risha Desai | I ran relevance evaluation on the 31-message labeled WhatsApp evaluation subset we picked, and compared those predictions against our chosen ground-truth. I identified 7 false negatives and 2 false positives and analyzed which of those errors were context and slang failures vs planned/future-label inconsistencies. The baseline relevance evaluation = 7 FN, 2 FP. The later count-plans improved recall but had too many casual chatting false positives. | The evaluation worked and the error analysis was completed, but relevance classification still missed some context-dependent messages and informal language messages. | The evidence is in `output/evaluations/classification.json`. | I will revisit the planned/future-event relevance policy next week and ensure the labels are consistent with that policy, rerun the same evaluation, and compare the updated precision, recall, and F1 (our important metrics). | 
| Priyanka Ganguly | I evaluated Distil-Whisper Small and Whisper Small on Nigerian-accented English audio using the same validation samples. I conducted model comparisons on 30, 50, and 100 validation clips and fine-tuned Whisper Small on Nigerian-accented English audio to improve transcription accuracy. | Worked: Whisper Small achieved lower WER than Distil-Whisper on the 30- and 100-clip comparisons. Fine-tuning Whisper Small reduced WER from 0.321 to 0.216 on 100 validation clips, representing a relative reduction of approximately 32.7%. | [Google Colab experiment](https://colab.research.google.com/drive/1Ba0hFutu98B9gEcrXRTVKFOdV_9Z3mNd); `notebooks/priyanka_asr_model_evaluation.ipynb` | Compare candidate ASR models on identical audio samples, measure inference runtime, and evaluate transcription accuracy for names, locations, and phone numbers. |




---

## Week 8 — Stress-Test: Reliability on Hidden Data

**Deliverable during Week 9 Lab:** Hidden-test results (as provided by the TA), analysis of at least three important failure cases, and a prioritized improvement plan.

- **Submitted system version/commit:** https://github.com/SCU-CSEN166/Dandelion2/commit/e35da5f04db92f3edc9932caa8dff315902ea8e8

- **Hidden-test metrics and leaderboard result:** 

| Component | Initial hidden-test performance |
|---|---|
| Participant count extraction | All cases correct (initial hidden test week 8) |
| Activity type extraction | Approximately 0.88 F1 |
| Relevance classification | Approximately 0.88 F1 |
| PII anonymization | Approximately 0.94 F1 |
| Duplicate detection | 0.00 F1 |

Participant count extraction performed the best in the initial hidden-test evaluation. Duplicate detection scored a 0 on F1 simply because it was not fully implemented in the version we tested.

- **Difference from development results:** Compared to our week 7 model, this updated model works a lot better. Notably, for extraction, participant count and activity type both got around 50% for the F1 score. However, for this hidden test set, our model got ~88% for both metrics, which is a great improvement. Our other models, such as anonymization and classification, performed about the same, getting about a 90% F1 score compared to Week 7 developmental data.

| Failure case / category | What went wrong | Possible cause | Severity / user impact | Proposed fix |
|---|---|---|---|---|
| Kenyan names and place names | “Faith Achieng” became “faith aching”; both models changed “Kampi ya Moto” to “Campi Amoto.” | Local names and pronunciations may be underrepresented in the model's training data. | High: incorrect names or locations can affect referrals, anonymization, and extraction. | I could add a reviewed glossary of local names and places. I could also measure name and location accuracy separately |
| Phone-number transcription | Distil-Whisper split up digits on several clips. The results would end up being inaccurate. Whisper Small did better on this sample. | Fast sequences of spoken digits are easy to confuse or format inconsistently. | High: a wrong number can prevent follow-up with a participant. | To improve, we could track the exact digit accuracy separately and/or flag phone numbers for human verification.|
| Repetitions and omitted details | Both models repeated part of the “Monday” phrase in message 7. Distil-Whisper also missed some follow-up details in message 6. | Conversational speech or decoding errors could have caused this. | Medium to high: repeated or missing details can make follow-up actions confusing/not serve the full needs one would need in a follow-up. | I can review these errors against the reference transcripts and test more conversational clips. I can also verify the referrals/follow-ups. |
| Relevance false positives | msg03 and msg08 were TA-labeled Chit-chat, but the updated pipeline classified both as Event | might be counting planned activities too broadly so then also catching normal social plans like visiting someone | high impact because irrelevant chat might be turned into structured field reports | distinguish planned field activities from ordinary social/personal plans | 
| Duplicate detection | TA said msg02 duplicates msg 01, and msg10 duplicates msg 07, but the pipeline didn't find either of these and returned duplicate_of = none for both | might have been because duplicate detection isn't effectively comparing differently worded reports of the same event and we also need to work on a model specifically for duplication | medium-high impact, since the same field activity could be counted twice | work on a model for duplication and add this to pipeline, and compare event information like activity type, participant count, location/referrals, plus semantic similarity instead of just exact wording | 

### Changes attempted after stress-testing
| Change | Worked? (Yes / Partly / No) | Evidence | Keep, revise, or revert? |
|---|---|---|---|
| Count planned activities as relevant | Partly | In hidden set, msg04 (table banking) is caught as an event with 25 participants but msg03 and msg08 (casual chat about tea and a baby visit) are marked as events which is wrong. 9/10 correct before, 8/10 after. | Revise so that only planned field activities count and not social plans |
| Skip short messages and questions | Yes on our data, no effect on hidden set | Raised F1 from 0.61 to 0.84 on our 74 labeled WhatsApp messages. None of the hidden messages were short or questions, so it didn't change anything there. | Keep |
| BERT and GLiNER with public places list | Partly | In the hidden set, all 10 phone numbers were still hidden, but the phone number in msg02 was labeled [DATE_OF_BIRTH], and the misheard name "faith aching" wasn't hidden. | Keep and also fix the phone number label |
| Added regex patterns for M-Pesa codes, health record numbers, and police case numbers | Yes on our data | Synthetic recall went from 0.91 to 0.95. The hidden set doesn't have these codes, so it couldn't be tested there. | Keep |
| Added transcript reuse and configurable ASR model selection | Partly | Successfully reused all 10 saved hidden-test transcripts, allowing downstream anonymization, relevance classification, and extraction to run without repeating audio transcription. | Keep transcript reuse and configurable model selection. Conduct controlled runtime benchmarks to quantify computational efficiency. |

### Prioritized improvement plan

| Priority | Area | Planned improvement | Reason |
|---|---|---|---|
| High | Anonymization | Improve detection of names, spoken phone numbers, and other sensitive information in noisy transcripts. | Missed PII creates privacy risks. |
| High | ASR | Compare Distil-Whisper Small, Whisper Small, and Whisper Large using identical development samples, runtime measurements, and entity-level accuracy. | Transcription errors can affect every downstream component. |
| High | Relevance classification | Distinguish planned field activities from casual and personal plans. | Incorrect classification can introduce irrelevant information into official reports. |
| High | Duplicate detection | Improve duplicate matching using semantic similarity and extracted event information. | Duplicate reports can lead to inaccurate reporting and double-counting. |
| Medium | Information extraction | Improve activity categorization, participant counts, and status extraction. | Incorrect extraction can affect reporting accuracy. |
| Medium | Human oversight | Add review flags and explanations for records requiring manual verification. | Staff need to identify potentially unreliable outputs. |
| Medium | Reproducibility | Verify installation instructions, device compatibility, and evaluation commands. | The system should be accessible and reproducible for other users. |

### Individual contributions during that week
| Member | Work completed | Result (worked / partly / failed) | Evidence | Next step |
|---|---|---|---|---|
| Priyanka Ganguly | I compared Distil-Whisper Small and Whisper Small on Nigerian-accented English audio, Kenyan AfriSpeech-Dialog samples, and TA-provided Dandelion audio. I analyzed transcription accuracy, runtime, and errors involving local names, locations, and phone numbers. I also investigated Whisper Large as an alternative ASR model and assessed its computational requirements. | Worked: Whisper Small demonstrated better preservation of important entities on the Dandelion audio, correctly transcribing 8/20 names, 5/15 locations, and 9/10 phone numbers, compared with Distil-Whisper's 5/20 names, 4/15 locations, and 1/10 phone numbers in the documented comparison. These experiments highlighted tradeoffs between overall transcription accuracy, entity preservation, and computational efficiency. | [ASR & Model Evaluation Notebook](notebooks/priyanka_asr_model_evaluation.ipynb), [Hidden-test transcription commit](https://github.com/SCU-CSEN166/Dandelion2/commit/0408b8181ee7c9c04ad22e4058fa87eb4af7b4e2),[Failure analysis commit](https://github.com/SCU-CSEN166/Dandelion2/commit/a3d4fcdad5088ee6c3fc465f123b7c328144e651) | Conduct a standardized comparison of all three ASR models, record inference and model-loading times, and determine the most practical model for the final pipeline using development data. |
| Prableen Kakar | I worked on the next steps from Week 7 that I said I would do. I labeled the rest of the WhatsApp chat so we have 74 relevance labels instead of 31. A lot of the relevance mistakes were just short replies like "nice" or "got it" and questions, so I added two rules that mark those as irrelevant. I also added regex for M-Pesa codes, health record numbers, and police case numbers since the NER models missed them | On our labeled data, plans and the new rules together brought up relevance F1 from 0.58 to 0.84, and the 9 false alarms left were all us talking about the project. The regex raised synthetic anonymization recall from 0.91 to 0.95. On the hidden test set, it was kind of mixed. msg04 (table banking) got missed before, and now it gets caught with 25 participants. But msg03 and msg08 are casual chats that are now getting marked as events because they talk about plans like "who is bringing the tea for Saturday," so it went from 9/10 down to 8/10. Phone numbers were all still hidden, but GLiNER labeled the one in msg02 as [DATE_OF_BIRTH]. | Commits 4234454, 61f9300 and 0817bd1. Code: `src/relevance.py`, `src/anonymize.py`, `src/config.py`, `main.py`. Results: `output/evaluations/classification.json`, `output/evaluations/anonymization.json`. Hidden test before: `data/dandelion_hidden_test_tracker_filled.xlsx`, after: `output/HIDDEN_TEST_OUTPUT.csv` | Change how plans count so only planned field activities are relevant and not social stuff like visits or bringing tea. Also fix the phone number getting labeled as date of birth. |
| Risha Desai | I organized the outputs from the 10 hidden-test audio messages and tracked each message's transcription, anonymized text, relevance result, activity type, participant count, duplicate status, and preliminary error notes. I compared the pipeline behavior across the 10 unseen messages. Then I documented preliminary successes and failures, as well as identified cases that need further investigation once TA ground truth became available. I created the hidden-test tracking and observation files and committed those to Git. Once the outputs/transcripts were released, I had a way to distinguish actual failures from guesses based on the team's output. The second part I worked on was improving the pipeline's efficiency. From the feedback we were given by the professor, we changed the pipeline workflow so that saved transcripts could be reused. Then I added support for supplying a transcript that was already generated instead of automatically rerunning Whisper. I made the ASR model configurable for future comparisons. I tested the workflow using all 10 hidden-test transcript files and verified that the 10 could be reused successfully. There are now separate `Archive/main_moreefficient.py` and `Archive/transcribe_moreefficient.py` versions so my teammates could test and review without immediately replacing the original pipeline files. | The hidden-test outputs were successfully organized for analysis. The transcript reuse worked for all 10/10 saved hidden-test transcripts. We now have repeated downstream runs that can help avoid performing ASR again. My teammates observed that it is slightly more efficient. The ASR support provides us with a cleaner way to test a larger Whisper model later on. We don't have a runtime benchmark yet, and no measured percentage of the speed improvement. We haven't used Whisper Large on this workflow yet. The transcript reuse improves the experimentation efficiency but not the transcription accuracy yet. The ASR errors that are already present in the saved transcript will still go into the anonymization, relevance, and extraction when the transcript is reused. | My evidence can be found in `Archive/main_moreefficient.py`, `Archive/transcribe_moreefficient.py`, and `Archive/hidden_test_observations.md`. We also have the successfully saved transcripts for all 10 hidden-test messages, the hidden-test tracker, and the hidden-test output/transcript files. | For next steps, I will test Whisper Large on the same 10 hidden-test audio clips so the comparison is controlled. Then, this will be compared with the current Whisper Small result (10.0% WER/5.6% CER) and Distil-Whisper result. Not only will WER/CER be measured, but also errors that matter specifically for Dandelion's mission, like Kenyan/local names, location names, and phone numbers. I will measure runtime too, since Whisper Large might be more accurate but more computationally expensive. I will choose the best ASR option and reuse the same saved transcripts while the rest of the team continues to test anonymization, relevance, and extraction. This avoids rerunning Whisper and keeps the downstream comparisons consistent. We will formally measure the efficiency improvement and have actual proof next instead of only saying it "felt faster." |
| Oliver Ortiz | This week, I first worked on running the hidden test cases given to us and reviewed the output for what our areas of improvement were going to be. I also analyzed our extraction model to determine whether NuExtract or FlanT5 would perform better. Additionally, I refactored some of our code in `src/` so that it can be more easily read, understood, and expanded upon. Finally, I implemented the duplication model into our full end-to-end run. | Overall, our system handled the full-test data well. Of course, there is room for improvement; however, the extraction model that I worked on performed extremely well. In most metrics, both NuExtract and FlanT5 scored over 80% for F1, Recall, Precision, and Accuracy. FlanT5 scored the best at extracting participant count, in which it succeeded 100% of the time; however, it struggled with extracting activity type, getting an F1 score of around 70%. | `src/` for refactor, `output/HIDDEN_TEST_OUTPUT.csv` for hidden test results, and `output/evaluations/extraction_flan-t5.json` and `output/evaluations/hidden_test.json` for tests involving FlanT5 vs NuExtract. | Next steps from here for me would be choosing which model to pick as the main/primary model for our full end-to-end run-through (NuExtract vs FlanT5). Having not taken speed into consideration just yet, I suspect I will end up using both models for different extraction jobs, such as using FlanT5 for extracting participant count and NuExtract for extracting other data. |


---

## Week 9 — Responsible AI, Peer Testing, and Final Delivery

**Deliverable during Week 10 Lab:** Document peer-testing feedback, Responsible AI concerns, changes made in response, and the final runnable system. Submit the final project report as instructed.

### Peer testing
- **Team evaluated:** Dandelion 3
- **One thing that worked well:** Their extraction did good on clear field reports. When we gave it a nutrition training report it marked it as an Event, pulled out "nutrition training session" as the activity, got the 14 participants right and hid the location. Their relevance filter also took out most of the obvious casual messages, like the football comment, asking for the WiFi, and a recipe and a meme.
- **One meaningful failure:** One failure we observed was some information not being properly anonymized. For example, when we tested the message "Updated Mama Achieng's contact number in our records to 0712.345.678 after her follow-up visit", the anonymized result was "Updated [PERSON]'s contact number in our records to 0712.345.678 after her follow-up visit", which failed to anonymize the phone number 0712.345.678. Another issue was messages being marked as duplicates even though they were not actually duplicates. For example, "Visited [PERSON]'s homestead today, gave 2 goats as part of the livelihood program. She was [AGE] and very happy with the support" and "Also left some information pamphlets about the livelihood program with her" were marked as duplicates, even though they are saying different things.
- **One actionable recommendation:** One recommendation we have is to normalize phone numbers before anonymization and expand phone matching to separators (periods, spaces, hyphens). We also think it could be helpful to test specifically Kenyan forms such as 0712.345.678, 0712 345 678, 0712-345-678 and +254712345678.
- **Feedback received from another team:** The team that tested ours said our anonymization was pretty good and caught a lot of the private info, including many names and locations. The main problem they ran into was that the evaluation script from our How to Run section gave them an error when they ran it. They also recommended adding more event type categories since a lot of messages were getting labeled as "Other".

### Responsible AI assessment
- **Potential harms or affected users:** One potential problem is data being wrongly extracted and leading to an incorrect conclusion for those looking at the data. For example, if the extraction model mistakenly extracts participant count as 20, even though the message indicated there were only 2 participants, that could be harmful for Dandelion if there is incorrect program records that report misinformation. If we get the participant count wrong, then Dandelion will have inaccurate program records and reporting. If we have false Event classification then casual and social chatting will enter Dandelion's structured data. If we miss duplicates then the same intervention will be counted twice. If PII leaks then the names, phones, and health information will be exposed. If there are ASR mistakes on names and locations then the wrong person or location will be associated with a field report. 

- **Privacy and data handling:** We are using local models from Hugging Face, so there are less privacy concerns with model use. The pipeline removes/masks names, phone numbers, and other PII, whereas the reviewed public entities/locations can be kept visible. However, there will need to be consideration for how data is collected and stored in this folder. For example, this folder might contain real data from many sources that must be protected from someone accessing it. Local models reduce the need to send raw WhatsApp data to an external model API. Raw WhatsApp exports/audio themselves might contain sensitive personal/health data. The generated outputs might still contain PII if anonymization fails. Access/storage/repo permissions still matter a lot. We are not committing real Dandelion data to a public GitHub repo. Human verification is still needed for anonymization cases that are uncertain. Also, we didn't ever use real Dandelion WhatsApp data. We used synthetic, public, team-created, or TA-provided data for the project. We added `.gitignore` protection for transcript/cache outputs.

- **Reliability and unsupported claims:** We evaluated individual pipeline components and the integrated system using synthetic, public, and TA Lab datasets. For ASR, we compared Distil-Whisper Small, Whisper Small, and Whisper Large v3 using WER, CER, inference runtime, and entity-level recall. Whisper Small achieved the lowest WER of 0.363 on the Nigerian-accented development dataset. On the 10 released TA audio recordings, Distil-Whisper achieved a WER of 0.167, Whisper Small achieved 0.192, and Whisper Large achieved 0.093. Although Whisper Large performed best on the released audio, Whisper Small remained our final default due to its balance between accuracy and computational efficiency. The final integrated evaluation achieved F1 scores of 1.000 for relevance classification, 0.978 for PII anonymization, 0.714 for activity type extraction, 0.714 for participant count extraction, and 0.667 for duplicate detection. These results do not establish performance on real Dandelion Africa WhatsApp data. ASR errors can propagate into anonymization and extraction, so structured outputs should be verified by staff rather than treated as ground truth.

- **Fairness, accessibility, and usability:** ASR was tested on Nigerian-accented English and a small sample of Kenyan, Swahili-accented English. Since errors included local names and places, performance may vary across accents and languages not represented in the tests, potentially affecting Dandelion users disproportionately. The different accents, speaking styles, and names/locations can affect ASR/anonymization performance. We wanted to make sure we didn't only evaluate standard U.S. English. Even with this though, the datasets are still limited and don't represent all Dandelion speakers or real field conditions. Phone-number transcription can also vary, and larger models need more compute. ASR mistakes can affect local names, places, and the spoken numbers. This is why we want the system to support staff review, not replace human judgement. Our Apple Silicon smoke test found that MPS caused extraction to crash; the documented CPU path worked but was slower. A compatible NVIDIA GPU is optional, though access to hosted GPU compute may have cost or availability limits.

- **Human oversight:** Dandelion staff should review transcripts and extracted records before using them for referrals, reporting, or follow-up. The system is designed to support decision-making rather than replace human judgment. Staff should verify names, phone numbers, locations, participant counts, activity status, potential duplicates, sensitive health information, and PII anonymization. During final pipeline QA, the phrase "cervical cancer screening camp" was incorrectly anonymized as `[LOCATION]`, affecting downstream extraction. Although the system flagged the record for human review, the review reason did not specifically identify the lost activity information. The CSV and JSON outputs include `needs_review` and `review_reasons` fields to help staff prioritize manual verification.

- **Remaining limitations:**
  - **Data and generalization:** We still don't have access to Dandelion's real WhatsApp data, so the synthetic/public data might not match their real language/audio. The hidden test was also a small dataset with only 10 messages. 
  - **ASR and relevance:** The Kenyan names and place names are still difficult for ASR. The relevance did improve to 10/10 with an F1 score of 1.000. These were TA-provided messages, so again, we can't claim relevance is solved on real Dandelion data. 
  - **Extraction:** The activity labels might still need normalization. Activity type F1 was 0.714 and participant count F1 was also 0.714. 
  - **Duplicate detection:** The unseen synthetic holdout F1 score was 0.952, but the dataset is only 20 synthetic pairs. On the final TA hidden-test, duplicate precision was 1.000, recall was 0.500, and F1 was 0.667. Unfortunately though, one of the two hidden duplicates was still missed. 
  - **Device and reproducibility:** Apple MPS caused issues during testing, CPU fallback worked, but it was slower. The final reproducibility QA later passed 7/7 checks. 
  - **Integrated pipeline:** The final QA passed 5/6 cases. The failed case involved the phrase "cervical cancer screening camp," which was incorrectly anonymized as `[LOCATION]`. This removed useful activity information and caused downstream extraction problems. The system did flag the case for human review. 
  - **PII anonymization:** The final PII F1 score was 0.978, which was strong but imperfect. Two PII items were still missed in the final hidden evaluation.

### Why this matters for Dandelion Africa
Anonymization is important because names and phone numbers are protected, as well as sensitive field information. Duplicate detection helps avoid double-counting the same activity or intervention and saves time for Dandelion and organizes their information better. Having participant/activity extraction can reduce manual work when taking WhatsApp raw data and turning that into structured records. Public locations are kept open while the private ones are masked so that reporting context is still available without exposing unnecessary PII. Lastly, having `needs_review` or human verification involved keeps staff as the final check when the model is uncertain instead of treating AI output as ground truth. 

### Final improvements and outcomes
| Feedback / issue | Change made | Worked? (Yes / Partly / No) | Evidence | Remaining limitation |
|---|---|---|---|---|
| NuExtract and FlanT5 both perform better in some tasks and worse in other tasks. Neither one is perfect | Allow either NuExtract or FlanT5 to run in our system | Partly. This issue is not gone, but it gives the user more control over which model they want to use. | `src/extract.py` | Still having to decide the tradeoff between wanting participant_count to be more accurate by using FlanT5 or wanting activity type to be more accurate and using NuExtract. The final hidden-test activity-type F1 was 0.714 and participant count F1 was 0.714, confirming extraction as not perfect.|
| The hidden test missed true duplicate reports. The new duplicate development evaluation baseline showed FP + FN problems. | We created 20 labeled duplicate/non-duplicate development pairs. We added the duplicate evaluator and a threshold sweep, as well as fuzzy phrase matching and increased weighting of extracted event fields. Lastly, we added conflict checks for location, activity, count, and status. | Yes on the development set | The baseline had precision of 0.583, recall of 0.7, F1 of 0.636. This improved to precision of 1.000, recall of 1.000, and F1 of 1.000. The files this is shown in are `data/duplicate_dev_cases.json`, `output/evaluations/duplicates_baseline.json`, `output/evaluations/duplicates_improved.json`, `data/duplicate_unseen_cases.json`, and `output/evaluations/duplicates_unseen_final.json`. | The remaining limitations are that there are only 20 synthetic development cases and the same cases informed the changes. We have the unseen 20-pair result: TP 10, FP 1, FN 0, TN 9, accuracy 0.95, precision 0.909, recall 1.000, and F1 0.952. The final TA hidden-test duplicate result was precision 1.000, recall 0.500, F1 0.667, which means 1 of the 2 true duplicates was still missed. |
| D3 leaked a phone number written with dots so we checked if ours had the same problem | Tested our phone regex on 9 Kenyan formats. All were caught but "0722, 000, 917" (commas, the way Whisper sometimes writes slow digits) only hid the first part, so I added commas to the speech-to-text phone pattern | Yes | "0722, 000, 917" is fully hidden now. Synthetic (F1 0.87) and WhatsApp (F1 0.96) scores stayed the same and all 10 phone numbers in the hidden test transcripts are still caught | It can also hide a list of small numbers if it starts with 0 and then 1 or 7, like "07, 10, 12", but that's not that common and hiding too much is safer than accidentally leaking |
| We only ever tested anonymization on clean typed text, but transcripts are messy | I wrote a stress test (`uv run -m src.evaluation.asr_noise`) that messes up our synthetic messages the way Whisper does: all lowercase with no punctuation, digits said as words, commas between digits, misspelled names, and all of them at once. Then it checks how much PII still gets hidden | Yes | Clean text recall is 0.955. With the noise it dropped a lot, the worst was 0.52 with everything combined. This is what showed me what to fix in the next row. Results are in `output/evaluations/anonymization_asr_noise.json` | The noise is made up by us, so it's close to what Whisper does but not exactly the same |
| Hidden test transcripts still leaked PII, mostly phone numbers said out loud ("zero seven one two...") and names in lowercase or that only show up once | Made it read spoken digits (including "double" and "triple") as phone numbers and IDs, catch names after "this is", "my name is" or "___ here", remember a name once it's found so it gets hidden everywhere else in the chat, and run BERT again on lowercase transcripts with the words capitalized so it can find names | Yes | Hidden test PII hidden went from 41/46 to 43/46, and msg02's phone is labeled `[PHONE]` now instead of `[DATE_OF_BIRTH]`. Stress test recall went up: lowercase 0.64 to 0.82, spoken digits 0.86 to 0.94, commas 0.92 to 0.95, all combined 0.52 to 0.70. Synthetic (F1 0.87) and WhatsApp (F1 0.96) stayed the same. The final integrated hidden test evaluation later reached: TP 44, FP 0, FN 2, precision 1.000, recall 0.957, and F1 0.978. | The 3 left are all Nakuru, which we keep visible on purpose because it's a county and staff need to know where things happened. Misspelled names still get through about the same as before (0.80) |
| msg03 was still marked as an event (score 0.51) | Changed relevance so it scores "an activity that happened" and "a plan for an upcoming activity" separately and adds them up, and the casual description now lists social plans like visits, celebrations, gifts, food, travel and errands. I also made a 30 message set of field plans vs social plans to test it on | Yes | Hidden test relevance is 10/10 now. Plans set went from 24/30 to 27/30 (F1 0.833 to 0.909). The 74 labeled WhatsApp messages stayed at F1 0.844 and no message changed. The final hidden metrics are relevance precision of 1.000, recall 1.000, and F1 of 1.000.  | I wrote the 30 plan messages myself, so that score is probably higher than it would be on real messages |
| Staff can't tell which relevance decisions were close calls | Added an `uncertain` flag when the score is within 0.25 of the cutoff, and it shows up in `review_reasons` | Partly | On the 74 labeled WhatsApp messages it flags 18 and 8 of the 10 mistakes are in those 18. On the plans set it only caught 1 of the 3 mistakes | I picked 0.25 by looking at the same 74 messages, so it might not work as well on new messages |
| NuExtract crashed using Apple MPS during full-pipeline smoke test, and the CPU fallback was needed, we investigated dependency/setup reproducibility. | Documented both setup paths, and disabled MPS by default so Apple Silicon uses CPU, therefore the pipeline could fall back to CPU when MPS was problematic, now the final repo uses normal uv sync, and we performed reproducibility testing on the final setup | Partly: the final install command is `uv sync` and CPU fallback worked, the final reproducibility QA = 7/7 and passed | `pyproject.toml`, `uv.lock`, `src/utils.py`, Setup and Reproducibility instructions, `output/evaluations/final_reproducibility_qa.json` | Apple MPS still has device-specific compatibility issues, so CPU fallback works but is a lot slower, therefore GPU/Colab is preferable for computationally expensive runs |
| The final output did not clearly tell staff which records need a person to review | Added `needs_review` and `review_reasons` to report JSON and CSV, including reasons for uncertain relevance, audio, redactions, extraction fields, `other` categories, and possible duplicates | Partly: output shape was checked with a synthetic message; The review fields were tested in the final integrated pipeline QA. The failed cervical-screening case was correctly flagged for human review, and the final hidden-test outputs also included the review fields. | `main.py` `output/evaluations/final_pipeline_qa.json`, `output/reports.json`, `output/reports.csv`, `data/final_pipeline_qa_cases.json` | The review logic works, but we haven't evaluated precision/recall or usefulness of the review flags themselves, some cases might be over or under flagged, so human review is still required. |
| Too many extracted activity types could become `other`, losing useful detail | Added a few activity categories and a source-grounded `activity_description` field so a broad category does not discard the activity wording | Partly: schema/output support is implemented; the final hidden-test activity type F1 = 0.714, so activity classification/normalization still isn't perfect, but the implementation is working | `src/extract.py`, `main.py`, `output/evaluations/hidden_test_final.json` , `output/reports.json` | The activity labels still aren't consistently normalized, some outputs are still in the wrong categories, and activity type F1 of 0.714 shows us that the extraction layer still needs improvement |
| The ASR choice needed an accuracy/efficiency comparison with Kenyan entity checks | Implemented a configurable evaluation framework comparing Distil-Whisper Small, Whisper Small, and Whisper Large v3 using WER, CER, model-loading time, inference runtime, real-time factor, and exact recall for names, locations, and phone numbers. | Yes. On the Nigerian-accented development dataset, WER was 0.426, 0.363, and 0.369, respectively. On the 10 released TA audio recordings, WER was 0.167, 0.192, and 0.093, with inference runtimes of 18.54, 43.58, and 114.40 seconds, respectively. Phone-number recall was 10%, 90%, and 100%. | [ASR evaluation code](src/evaluation/transcription.py); [Development results](output/evaluations/transcription_dev.json); [Released audio results](output/evaluations/transcription_holdout.json); [ASR & Model Evaluation Notebook](notebooks/priyanka_asr_model_evaluation.ipynb) | Whisper Small remained the practical final default because of its balance between accuracy and computational efficiency. Whisper Large achieved the lowest WER on the released audio but required more computational resources. Local names and locations remain challenging across all three models. |
| Duplicate improvement needed an unseen validation result | Ran the existing detector on the separate 20-pair unseen holdout without tuning on it | Partly: recall 1.000, precision 0.909, F1 0.952; one non-duplicate pair was flagged as a duplicate. The final hidden-test result is the duplicate precision of 1.000, recall of 0.500, F1 of 0.667, so 1 of the 2 true hidden duplicates was still missed. | `data/duplicate_unseen_cases.json`, `output/evaluations/duplicates_unseen_final.json` , `output/evaluations/hidden_test_final.json` | Preserve this holdout result; do not tune against it. The unseen set is still synthetic, final hidden-test recall was only 0.5, more diverse duplicate/non-duplicate examples are still needed. |
| The older Week 8 hidden-test numbers weren't representative of the final pipeline anymore since relevance, anonymization, duplicate detection, extraction, and ASR/model choices had all changed later on. We wanted one final end-to-end evaluation on the same TA hidden set. | We ran the final pipeline on all TA hidden audio messages, used the final Whisper Small configuration, while also reusing the already-produced Whisper Small transcripts rather than unnecessarily rerunning ASR, generated the final structured outputs, and ran the hidden-test evaluator against these outputs. Lastly we recorded the final reports and metrics in the repo. | Partly: some components were still imperfect. We had final results of: relevance: TP 8, FP 0, FN 0, TN 2, accuracy 1.000, precision 1.000, recall 1.000, F1 1.000, activity type: accuracy 0.700, precision 0.833, recall 0.625, F1 0.714, participant count: accuracy 0.700, precision 0.833, recall 0.625, F1 0.714, duplicate detection: accuracy 0.900, precision 1.000, recall 0.500, F1 0.667, and PII/anonymization: precision 1.000, recall 0.957, F1 0.978. Some concrete examples: msg03, msg08 were finally classified correctly as chit-chat, msg 02 was correctly identified as a possible duplicate of msg01, msg10 still failed to match msg07 as a duplicate, msg06 participant count was predicted as 38 instead of 35. | `output/evaluations/hidden_test_final.json` , `output/reports.csv` , `output/reports.json` and the final-output commit: fedcdeb | Hidden set contains only 10 messages, perfect relevance on 10 messages doesn't prove we can generalize anything to real Dandelion data, activity extraction and participant extraction still aren't perfect, duplicate recall was only 0.5, so one of the two hidden duplicates was missed, PII performance was great but not perfect, the real Dandelion production data still hasn't been tested | 
| The individual component evaluations could pass but the full pipeline was still failing since one stage can damage another. For ex, anonymization could remove useful words before extraction happens. | We created a dedicated 6-case final pipeline QA dataset. An evaluator was added to run cases through anonymization, relevance, extraction, duplicate detection, and review flag logic. We checked expected outputs across stages rather than evaluating only one model at a time, then saved these final QA results. | Partly: result: 5 out of the 6 cases passed, passed: `qa_event_01`, `qa_social_01`, `qa_pii_01`, `qa_duplicate_01`, `qa_duplicate_02`, and failed: `qa_screening_01`. The phrase "cervical cancer screening camp" was incorrectly treated as `[LOCATION]`, which removed useful activity information, so downstream extraction was therefore affected. Additionally, the pipeline did flag the record for human review. | `data/final_pipeline_qa_cases.json` `src/evaluation/final_pipeline_qa.py` `output/evaluations/final_pipeline_qa.json` | The remaining limitations are that anonymization errors can propagate downstream into extraction, as we saw. Public location/entity logic can still damage valid activity wording. We only used 6 integrated regression cases. More of these regression cases should cover more Kenyan locations, health activities, malformed transcripts, and unusual/odd/slang event wording. Human review is still needed for flagged cases. | 
| The project had many model changes, evaluation scripts, device-handling fixes, and setup changes, so verifying that the final repo could still be installed and that the major evaluation paths still run is important. | We performed a final reproducibility pass on the repo, checked the final installation workflow, verified the major evaluation commands and pipeline paths, checked that the current code/results matched the README setup rather than using old instructions. We also verified the final installation instruction to be `uv sync` not `uv sync --extra cpu`. The final reproducibility QA covered fresh install, basic run-through of the end-to-end pipeline, classification eval, anonymization eval, ASR eval, unseen duplicate eval, and integrated duplicate detection. | Yes for the reproducibility QA itself. The result was 7/7 checks passed. The normal `uv sync` setup worked, final eval paths were verified, and the earlier CPU/GPU extra instructions were removed since they are now stale. | `output/evaluations/final_reproducibility_qa.json` , `pyproject.toml` , `uv.lock` , `src/utils.py` updated the final Setup/Reproducibility section for the README | The Apple MPS issue with NuExtract is still there. CPU fallback works but is much slower. The large ASR/model runs benefit from using GPU in Colab. This reproducibility testing can't promise identical performance for every operating system or hardware system out there. | 
| The final repo review found stale outputs and some transcript/cache files that might contradict the final results, or confuse someone trying to reproduce, or create some privacy risks if those raw transcripts were ever committed. | We removed the stale `output/messages.json` since it represented an older pipeline state and contradicted the final run. We fixed the final pipeline QA evaluator after we had the wrong file version issue. The accidental duplicate evaluator file was removed as well as the tracked empty `output/transcript_cache.json` and the temporary raw transcript/cache outputs before committing. We added `.gitignore` protections for: `output/*cache*.json` and `output/*transcripts*.csv`. Made sure to check `Archive/` before just deleting historical files and checked out the WhatsApp test before deciding to preserve it or not. We kept the final eval outputs that are actually useful for verification. We kept final `reports.csv`, `reports.json`, and evaluation JSON files for reproducible evidence. | Yes for cleaning up and keeping privacy a priority. The transcript/cache outputs are now ignored, stale artifacts were removed, kept the final reports/eval files, the current QA evaluator is valid Python, there were no Python syntax errors or JSON syntax errors. | `.gitignore` `src/evaluation/final_pipeline_qa.py` `output/evaluations/final_pipeline_qa.json` `output/evaluations/hidden_test_final.json` `output/reports.csv` `output/reports.json` `Archive/` | The remaining limitations are that privacy still depends on not committing raw real-world transcripts or private WhatsApp data in future use. Future contributors or Dandelion staff still need to follow the data and privacy rules. | 

### Individual contributions during that week
| Member | Final implementation / evaluation / documentation contribution | Result (worked / partly / failed) | Evidence | Reflection / remaining work |
|---|---|---|---|---|
| Oliver Ortiz | In our Repo, I wrote up the setup and reproducibility guide which can run on Google Colab for peer reviewing and so that Dandelion Africa can test our model. During peer reviewing, I cloned Dandelion 3's repo to a Colab and ran their system on test data, reporting the results to the group for further analysis. I also looked further into one limitation I saw in Dandelion 3's system and reported it to our README | Worked. The setup instructions seemed to allow for easy setup, at least for our peer reviewers. I was also able to successfully run Dandelion 3's system with their setup instructions. | https://github.com/SCU-CSEN166/Dandelion2/commit/37c655ea58ae4b7e7f8c8fc62a0e4ae6e0a964fa for setup commit. | Overall, we have created a very thorough and robust system that can be run with various types of data and will produce a formatted result that can be used in various ways. There are of course issues with some of our models, and some of our metrics are not as high as we hoped, however we found that with human oversight, this data and end-to-end pipeline can help Dandelion Africa organize and archive their work. |
| Priyanka Ganguly | I implemented a configurable ASR evaluation framework comparing Distil-Whisper Small, Whisper Small, and Whisper Large v3 using WER, CER, model-loading time, inference runtime, real-time factor, and exact recall for names, locations, and phone numbers. I prepared reference transcripts and entity-target files, completed the development and released-audio benchmarks, and saved the results in the repository. Beyond ASR, I expanded activity descriptions and categories, implemented `needs_review` and `review_reasons` fields in CSV/JSON outputs, updated CPU/CUDA dependency configurations, contributed to peer-testing analysis, and documented Responsible AI considerations. | Worked, with remaining limitations. On the Nigerian-accented development dataset, Whisper Small achieved the lowest WER of 0.363, compared with Distil-Whisper's 0.426 and Whisper Large's 0.369. On the 10 released TA audio recordings, Whisper Large achieved the lowest WER of 0.093. Whisper Small correctly transcribed 8/20 names, 5/15 locations, and 9/10 phone numbers, compared with Distil-Whisper's 5/20, 4/15, and 1/10, respectively. Inference runtimes on the released audio were 18.54 seconds for Distil-Whisper, 43.58 seconds for Whisper Small, and 114.40 seconds for Whisper Large. Whisper Small remained the final default because of its balance of accuracy, entity preservation, and computational efficiency. CPU dependency synchronization and code compilation passed, and human review flags were successfully integrated into the pipeline. | [ASR evaluator](src/evaluation/transcription.py); [Development results](output/evaluations/transcription_dev.json); [Released audio results](output/evaluations/transcription_holdout.json); [Reference transcripts](data/dandelion_audio/asr_ground_truth.json); [Entity targets](data/dandelion_audio/asr_entity_targets.json); [ASR & Model Evaluation Notebook](notebooks/priyanka_asr_model_evaluation.ipynb); [Final implementation commit](https://github.com/SCU-CSEN166/Dandelion2/commit/90e39e1a642edb13e396eab3ab55f69e4192c2ee); [ASR benchmark results commit](https://github.com/SCU-CSEN166/Dandelion2/commit/73fcfc7f328c642ebd3a8416f724683f4530b2f4) | Through this project, I learned that selecting an ASR model requires more than comparing overall WER. Preserving names, locations, and contact information is especially important for Dandelion Africa because transcription errors can affect anonymization, referrals, and structured reports. The evaluation datasets remain small, and local names and locations continue to be challenging. Future work should evaluate larger and more diverse Kenyan audio datasets, investigate improvements to entity recognition, and validate the pipeline on authorized real-world data while maintaining human oversight. |
| Prableen Kakar | This week I worked on fixing the problems we found in the hidden test and peer testing. For relevance, msg03 and msg08 were casual that got marked as events because of the plans change I made in Week 8 so I tried 4 diff ways of describing relevant vs casual messages and tested each one on our 74 labeled WhatsApp messages and the 10 hidden ones. I also helped with peer testing D3 and wrote what worked well for them. Since their system leaked a phone number with dots in it, I checked if ours had the same problem. Ours caught all the formats except numbers with commas which is how Whisper sometimes writes digits read out slowly so I fixed that too. After that I wanted to see how anonymization does on messy transcripts, so I built a stress test that adds Whisper style mistakes to our synthetic set. It showed spoken phone numbers and lowercase names were leaking, so I fixed those and added name memory so a name found once gets hidden in the rest of the chat. I also went back to msg03 and changed relevance to score past activities and future plans separately, made a 30 message field plan vs social plan set to test it, and added an uncertain flag for scores close to the cutoff. | worked. Hidden test relevance is 10/10 now (msg03 and msg08 both fixed) and hidden test PII went from 41/46 to 43/46. Stress test recall with all the noise went from 0.52 to 0.70. Our normal anonymization scores stayed the same (F1 0.87 synthetic, 0.96 WhatsApp) and the 74 labeled WhatsApp messages stayed at F1 0.844. | Code: `src/relevance.py`, `src/anonymize.py`, `src/evaluation/asr_noise.py`, `data/relevance_plans_dev.json`. Results are in the final improvements table and `output/evaluations/`. | Misspelled names from ASR are still the hardest thing to catch. Also the plans set and the 0.25 uncertain margin were made and checked on our own data, so I would want to test them on real Dandelion messages. |
| Risha Desai | I worked mostly on duplicate detection, final evaluation, QA reproducibility, and repo cleanup. I made a 20-case duplicate development set, built the duplicate evaluator and threshold sweep, measured the baseline, analyzed false positives/false negatives, and then improved this duplicate algorithm. I made a separate 20-pair unseen duplicate holdout to test the improved detector on it, without having to tune against the holdout. <br> <br> Then, I ran our final pipeline on all 10 TA hidden audio messages using our final, confirmed, Whisper Small setup and saved transcripts (for efficiency), generated the final outputs, and ran the hidden test evaluator. I made and uploaded `data/final_pipeline_qa_cases.json` and used `src/evaluation/final_pipeline_qa.py` to run a 6-case regression suite to cover anonymization, relevance, extraction, duplicate detection, and human-review behavior: overall the whole pipeline. I looked into the cervical-screening case with this too, since it failed. <br><br> I performed the final reproducibility validation, checked if the installation and evaluation workflow was correct, updated the old CPU instructions, and made sure the final setup we have uses `uv sync`. I also smoke-tested the full D2 pipeline, found the Apple MPS issue, and verified that CPU fallback could work. During the peer testing in lab, I helped review D3's output and identified the phone-format privacy failure. <br><br> For the final repo cleanup, I fixed the broken QA evaluator setup, removed an accidental duplicate evaluator file and other old files, archived them too, and added protections for transcript/cache outputs, and ensured temporary transcript cache files weren't committed. I did a final reproducibility check by rerunning the current Colab setup and a message through the final pipeline, to also add an final example at the end of this document. I updated the README in general, confirming all paths to the repo.| Duplicate development performance took precision from 0.583, recall 0.700, and F1 0.636 to precision 1.000, recall 1.000, and F1 1.000. On the unseen duplicate holdout, the detector achieved TP 10, FP 1, FN 0, TN 9, accuracy 0.950, precision 0.909, recall 1.000, and F1 0.952. <br><br> On the final TA hidden test, relevance F1 was 1.000, activity type F1 was 0.714, participant-count F1 was 0.714, duplicate F1 was 0.667, and PII F1 was 0.978. Duplicate precision was 1.000 and recall was 0.500, which means one of the two true duplicate pairs was still missed. <br><br> The integrated QA passed 5/6 cases. The one failed case involved "cervical cancer screening camp" being incorrectly anonymized as `[LOCATION]`, which had a domino effect and hurt downstream extraction, but the case was still flagged for human review. The final reproducibility QA passed 7/7 checks. I also verified that the documented Colab setup works and added a current example that produced the expected final structured output + the review fields. | Duplicate eval: `data/duplicate_dev_cases.json`, `src/evaluation/duplicates.py`, `src/duplicates.py`, `output/evaluations/duplicates_baseline.json`, `output/evaluations/duplicates_improved.json`, `data/duplicate_unseen_cases.json`, `output/evaluations/duplicates_unseen_final.json` <br><br> Final hidden test: `output/evaluations/hidden_test_final.json`, `output/reports.csv`, `output/reports.json` <br><br> Integrated QA: `data/final_pipeline_qa_cases.json`, `src/evaluation/final_pipeline_qa.py`, `output/evaluations/final_pipeline_qa.json` <br><br> Reproducibility/documentation: `output/evaluations/final_reproducibility_qa.json`, `.gitignore` <br><br> Relevant commits: 75f6bb9 (duplicate detection improvement), a57a24b (before/after evaluation evidence), 0b7d4f5 (unseen duplicate holdout), 3d464dd (archived old screenshots), fedcdeb (final hidden-test outputs). | The duplicate detector did a decent job on the unseen synthetic holdout, but the final hidden-test duplicate recall was only 0.500, so one of the two true duplicate pairs was still missed. The integrated QA passed 5/6 cases, with the main failure coming from over redacting on the cervical-screening phrase. This highlighted that anonymization errors can affect downstream extraction. Apple MPS also continued to cause issues, so CPU fallback is available but slower. Evaluation is based on synthetic, public, and TA-provided data, and is not real Dandelion field data. The unseen holdout should remain untouched, and human review is still important for the overall final pipeline.|



### Final submission checklist
- [X] Code and final system/prototype are in the repository
- [X] Setup and run instructions are complete and tested
- [X] Data sources, model versions, and dependencies are documented
- [X] Evaluation results are reported and compared with the baseline
- [X] Important failures and limitations are explained
- [X] Hidden-test and peer-feedback findings are addressed
- [X] Responsible AI considerations and human oversight are discussed
- [X] Every team member's contributions are documented for every week

**Final commit / release:** https://github.com/SCU-CSEN166/Dandelion2/commit/e3bb64d32c40d28c27b0b31da7e1a34f54caa8c7

Commit: e3bb64d
Parent: e3bb942


---

## Current example input and output

**Input:**
```bash
!uv run main.py --message "Today we held a family planning outreach in Nakuru with 31 women. Four participants were referred to the clinic for follow-up."
```

**Output:**
```json
{
  "id": "cli:0",
  "conversation": null,
  "timestamp": null,
  "sender": null,
  "text": "Today we held a family planning outreach in Nakuru with 31 women. Four participants were referred to the clinic for follow-up.",
  "relevance_score": 0.968,
  "status": "completed",
  "activity_type": "family planning outreach",
  "activity_description": "Today we held a family planning outreach in Nakuru with 31 women.",
  "location": "Nakuru",
  "participant_count": 31,
  "referrals": 4,
  "extraction_review_fields": [
    "referrals"
  ],
  "duplicate_of": null,
  "needs_review": true,
  "review_reasons": [
    "Verify the extracted referrals."
  ]
}
```

This example above explains that the final system identified the message as a relevant completed activity, extracted the family planning outreach, kept the public location of Nakuru visible, identified the 31 participants and 4 referrals, and didn't mark this message as a duplicate. The system also made sure the output was marked for human review since the extracted referral value needs to be verified. 

Difference from Week 6 example:
Nakuru is now preserved instead of being masked as `[LOCATION]`, the final output includes `activity_description`, duplicate information, `extraction_review_fields`, `needs_review`, and `review_reasons`. The system also can tell staff when part of the extracted record needs to be checked by humans manually. 

## Setup and Reproducibility

### Requirements
- Python 3.12 or newer and `uv`.
- `ffmpeg` for audio and WhatsApp voice-note inputs (`brew install ffmpeg` on macOS; `apt install ffmpeg` on Ubuntu/Colab).
- Internet access on first run to download the selected public Hugging Face models. No Hugging Face token is needed for the models used here.
- GPU is recommended, however it can run on CPU with slower inference times.

### Installation
1) Open a Colab Notebook by visiting https://colab.research.google.com and clicking "New notebook"
2) From the top menu bar, go to Runtime -> Change Runtime Type -> T4 GPU -> Save
3) Paste the following block into the first code section in Colab:
```
import os

if not os.path.exists("/content/Dandelion2"):
    !git clone https://github.com/SCU-CSEN166/Dandelion2.git /content/Dandelion2

%cd /content/Dandelion2
!git pull
!apt-get install -y ffmpeg
!pip install uv
!uv sync
```

### Run the system
Example commands (Note: first time running these commands takes time since the models must be downloaded. Subsequent runs on the same Colab will be faster):

```bash
!uv run main.py --input data/dandelion_audio
```
```bash
!uv run main.py --input data/afrispeech_kenya
```
```bash
!uv run main.py --message "Grace Wanjiru is handling them. Her number is 0712 345 678 if the clinic needs to reach her."
```
```bash
!uv run main.py --audio data/afrispeech_kenya/clip_00.wav
```

### Run evaluation
Compare ASR models on the Nigerian-accented development set. Use these results for model selection:
```bash
!uv run -m src.evaluation.transcription \
  --audio-dir data/nigerian_accented \
  --ground-truth data/nigerian_accented/ground_truth.json \
  --models distil-small whisper-small whisper-large --device cuda \
  --output output/evaluations/transcription_dev.json
```

After selecting a model, the released 10-clip set can be used for a post-selection check of WER/CER and exact name, location, and phone-number recall. Do not use these holdout results to tune or choose a model:
```bash
!uv run -m src.evaluation.transcription \
  --audio-dir data/dandelion_audio \
  --ground-truth data/dandelion_audio/asr_ground_truth.json \
  --entity-targets data/dandelion_audio/asr_entity_targets.json \
  --models distil-small whisper-small whisper-large --device cuda \
  --output output/evaluations/transcription_holdout.json
```

Rerun component evaluations on the same labeled sets after changes:
```bash
!uv run -m src.evaluation.anonymization \
  data/synthetic_unanonymized.json data/whatsapp_labels.json \
  --ner both --public-entities data/public_entities.json \
  --output output/evaluations/anonymization_final.json
!uv run -m src.evaluation.classification data/whatsapp_relevance_full.json \
  --count-plans --min-words 4 --skip-questions --public-entities data/public_entities.json \
  --output output/evaluations/classification_final.json
!uv run -m src.evaluation.duplicates \
  --input data/duplicate_unseen_cases.json \
  --output output/evaluations/duplicates_unseen_final.json
```

For the final end-to-end check, we use Whisper Small as the final default ASR since it gives us the best balance of transcription accuracy, entity preservation, and efficiency considering computation specifically. The command below runs the final pipeline configuration on the audio and then evaluates that CSV output that is produced. 
```bash
!uv run main.py --input data/dandelion_audio --limit 0 --asr-model openai/whisper-small.en
!uv run -m src.evaluation.hidden_test \
  --pipeline-output output/reports.csv \
  --output output/evaluations/hidden_test_final.json
```

### Repository structure
```text
Dandelion2/
├── README.md
├── main.py
├── pyproject.toml
├── notebooks/
│   └── priyanka_asr_model_evaluation.ipynb
├── src/
│   ├── anonymize.py, duplicates.py, extract.py, relevance.py, transcribe.py, config.py
│   └── evaluation/ # evaluation scripts
├── data/ # development/test data and evaluation ground truth
├── output/ # saved reports and evaluation results
└── Archive/ # older prototypes and historical experiment files
```


