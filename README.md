# Orchestration Notification Router

## Project Overview
This project is an intelligent notification routing system that evaluates incoming user messages and historical context to accurately determine whether a message should trigger a push notification (`notify`), be silently delivered (`digest`), or be hidden entirely (`mute`). It uses Google's Gemini LLM along with rule-based hard filters and context assembly to minimize unnecessary interruptions.

## Architecture Summary
The system operates on a robust 5-step pipeline:
1. **Profile Building:** Aggregates data from user preferences, groups, businesses, and message histories into centralized user profiles.
2. **Context Assembly:** Gathers historical evidence for the specific sender and resolves multimodal media (images/audio) via Gemini's vision and transcription capabilities.
3. **Hard Filters:** Applies rule-based heuristics (e.g., keyword flags, high business report thresholds) to catch obvious spam and append contextual flags without wasting LLM quota.
4. **LLM Reasoning:** Feeds the assembled context, flags, and historical evidence into `gemini-3.5-flash-lite` with strict routing instructions and decision rules.
5. **Post-Processing:** Validates the LLM output against strict enumerations for action and message type, applying safe fallbacks (`digest`/`unknown`) for invalid responses.

## Setup Instructions
1. Ensure you have Python installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Get a Google Gemini API Key:
   - Visit [Google AI Studio](https://aistudio.google.com/)
   - Sign in and click "Get API Key" to generate your `AQ.` standard Auth key.
4. Create a `.env` file in the root directory and add your key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## How to Run
To process the full unlabelled dataset (`messages.csv`) and generate predictions:
```bash
python code\main.py
```
This will generate and save the predictions to `dataset/output.csv`.

## How to Evaluate
To test the pipeline against the labelled ground-truth dataset (`sample_messages.csv`) and view accuracy metrics:
```bash
python eval\evaluate.py
```
This will output the Action/Type accuracy percentages and print a detailed mismatch report for analysis.

## Known Limitations
- **Rate Limits:** The free tier of the Gemini API enforces strict rate limits (e.g., 15 requests per minute). The pipeline automatically handles `429 Quota Exceeded` errors with a 15-second exponential backoff sleep.
- **Resume-Capable Logic:** If the script crashes or is interrupted mid-execution, re-running `main.py` will read the existing `dataset/output.csv` and intelligently skip already-processed messages to save time and API quota. It will specifically re-process rows that previously failed with "Rate limit" or "Fallback" errors.
- **Strict Familiarity Bias:** The LLM's prompt explicitly instructs it not to over-index on sender familiarity for the `notify` action. While this prevents annoying ping alerts for casual messages, it may occasionally aggressively route low-urgency transactional messages to `digest`.

## Advanced Edge Cases & Future Scalability

To handle production-level traffic and extreme edge cases, the following upgrades are planned:
1. **Asynchronous Processing:** Refactoring to use syncio to process messages concurrently, significantly boosting throughput while respecting rate limits.
2. **Schema Enforcement:** Migrating from Regex-based JSON parsing to Gemini API esponse_schema to guarantee 100% strictly formatted structured outputs.
3. **Heuristic Fallback Router:** Implementing a local Regex scanner to force 
otify on emergency keywords if the Gemini API goes offline during an emergency.
4. **Token Truncation:** Truncating excessively long inputs (e.g., massive copy-pasted documents) to 2000 characters to prevent context window overflow.
5. **Data Validation:** Adding rigorous schema validation before context assembly to drop corrupted rows missing primary keys (e.g., missing user_ids).
