CBL Tech-Test Bot



&#x09;This is a Python Chatbot that was built using Gemma 4. Via employing Ollama, Gemma 4 is able to run locally. There are five intents that it is able to answer: general chatting, retrieving current date and time, long-term memory storage and retrieval, and image analysis via the user's camera. Alongside long-term memory comes short term memory history during an active session.



&#x09;The software prerequisites for this project are Python, specifically v3.12.10, Ollama, and a compatible camera with OpenCV. The hardware requirements are at this website: [https://ai.google.dev/gemma/docs](https://ai.google.dev/gemma/docs) and here [https://gemma.ai/models/gemma-4/#previous-gemma-models](https://gemma.ai/models/gemma-4/#previous-gemma-models). The hardware I used were the following:

* OS: Windows 11
* Processor: AMD Ryzen 7 8845HS
* Memory: 16 GB RAM
* Graphics: AMD Radeon 780M integrated graphics.
* Dedicated GPU VRAM: None (integrated graphics only).
* Disk space: Allow at least 8 GB free for downloading and storing the Gemma model.
The specific Gemma LLM I used was Gemma 4 E2B (gemma4:e2b).
I selected this variant because it ran successfully on my hardware while and supported all intents like text generation and camera analysis.


**Ollama Installation**

1. Install Ollama from https://ollama.com/download
2. Using Command Prompt, or a different CLI, download the model with this command:

&#x09;	-------	ollama pull gemma4:e2b -------

3\. Make sure the model installation went through with this:

&#x09;	-------	ollama list -------

4\. Make sure that its also running before using the bot. use this to run it if it hasn't already started:

&#x09;	-------	ollama serve -------

**Local Ollama Connection**

The application uses LangChain's ChatOllama to connect to the locally running Ollama server at http://localhost:11434.

**Python Package Installation**

1. Keep Command Prompt or a different CLI open and create a virtual environment like so:

    python -m venv .venv

2. To activate it run:

    .venv\Scripts\activate

3. Install all required packages using:

    pip install langchain-ollama langchain-core opencv-python sentence-transformers faiss-cpu numpy matplotlib scikit-learn



&#x09;To run the bot, make sure everything is installed and running especially Ollama. Then run:

&#x09;	------- python main.py -------

As prompted on screen, type quit to quit and leave the chatbot.



&#x09;Some example conversations could be the following:

1. General conversation:
Input: Explain time-space compression.
Intent: chat
2. Time awareness:
Input: What time is it right now?
Intent: ask\_time
3. Long-term memory:
Input: Remember that I enjoy basketball.
Intent: memory\_write
Input: What sport do I enjoy?
Intent: memory\_read
4. Camera:
Input: Open my camera.
5. Intent: camera\_request





Like the example conversations above, the intent classifier was evaluated manually using 20 labeled test samples across all five categories, giving each intent 4 evaluations. The results were a 95% accuracy with 19/20 accurate predictions. This evaluation can be rerun using the following:

&#x09;------- python test\_intent.py -------

This also generates a png file of the confusion matrix (saves as confusion\_matrix.png).



These are the files in this project:

* main.py: Main chatbot and intent classification.
* memory.py: To develop long-term memory.
* test_intent.py: Intent classification evaluation.
* memories.csv: Stores original memory text.
* memory.index: FAISS vector index.
* confusion_matrix.png: Evaluation results.

