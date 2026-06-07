#### Prompt Enginering Assigment for Linguistic Instruments Research

The project focuses on the authomatic requesting the Gemini API and injecting different prompts to evaluate various prompt engineering techniques
```
.
├── data/
│ └── *_fact.txt # TXT files for testing
├── config.py # File Paths and variables from .env (API keys)
└── main.py # Entrypoint for program (Contain the pipeline classes)
```

##### Project Setup and Environment Preparation
Clone the repo
```
git clone https://github.com/notBlueSpaceThinker/Promt-Enginering-Assignment
cd Promt-Enginering-Assignment
```

Create and activate virual envitoment
```
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
```

Install dependencies
```
python -m pip install -r requirements.txt
```

Get your API key from following link
```
https://aistudio.google.com/app/projects
```

Create `.env` file and put this line in it
```
GEMINI_API_KEY = "YOUR_API_KEY"
```

##### Pipeline Architecture. Classes.
All the logic distributed between two classes:
###### `ContextManager`
This class acts as a file manager and and data holder for the pipeline. It isolates the file system logic.
- The instance is initialized with facts (finds all text files ending with `_fact.txt`) from the `/data` folder and loads their content into memory via pandas.Series
- `safe_response_data` method takes the raw LLM responses in pd.DataFrame format, creates `/results` folder (if not exists) and saves the data into folder as a CSV file.
- `load_response_data` loads data from `/results` folder, formatting it in pd.DataFrame.
###### `ModelPipeline`
This class is responsible for creating prompts, sending requests to the Gemini API, and collecting the responses
- When creating instance of class, you pass the `ContextManager` and list of prompt techniques you want to test (now available `["zero-shot", "few-shot", chain-of-thought]`)
- `Run` method sends requests to models API with particular prompt and prompt technique. Using `ContextManager` instance saves it to `\results` folder and returns pd.DataFrame instance of model responses (Columns - particular prompt tecnique. Rows - responces for API request with prompts from `\data`)

>`ModelPipeline` uses `make_request` function to send request with designated time.sleep() = 15. If you have free version of Gemini API, you better leave it like that, because Gemini severely limits time between requests.
