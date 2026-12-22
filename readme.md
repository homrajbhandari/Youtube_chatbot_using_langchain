# YouTube Chatbot using LangChain

A simple YouTube chatbot built using **LangChain** in Jupyter Notebook. It allows users to interact with YouTube video content by asking questions and receiving answers based on the video's transcript.

## Features
- Extracts transcripts from YouTube videos.
- Uses LangChain to process and manage video content.
- Allows users to ask questions about the video.
- Generates answers based on the video transcript.

## Technologies Used
- Python
- LangChain
- Jupyter Notebook
- YouTube Transcript API
- LLM (Large Language Model)

## Installation

Install the required dependencies:

```bash
pip install langchain langchain-community
pip install youtube-transcript-api
pip install jupyter
```

Install any additional LLM provider packages required by your notebook.

## How to Run

1. Clone this repository:

   ```bash
   git clone <repository-url>
   ```

2. Navigate to the project directory.

3. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open the `.ipynb` notebook file.

5. Configure your API key if required.

6. Run the notebook cells in order.

7. Provide a YouTube video URL and start asking questions about its content.

## Project Structure

```text
youtube-chatbot/
│
├── youtube_chatbot.ipynb
└── README.md
```

## Purpose

This project demonstrates how LangChain can be used to connect language models with external data sources, making it easier to interact with and understand YouTube video content.

## Author

Developed as a learning project using Python, LangChain, and Jupyter Notebook.