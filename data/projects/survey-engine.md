# Dynamic AI Survey Engine

## Survey Engine: overview
The Dynamic AI Survey Engine is an interview-style survey. An AI model writes follow-up questions in real time from the respondent's answers, instead of asking everyone only the same fixed questions.

## Survey Engine: three question modes
The Survey Engine has three modes. Script mode asks only prepared questions. Dynamic mode starts with one prepared question and then asks AI follow-ups. Hybrid mode asks all the prepared questions first and then AI follow-ups.

## Survey Engine: LLM and prompt engineering
The Survey Engine uses OpenAI GPT models. The prompt includes the respondent's last answer and the topic, and asks for one open-ended follow-up question in a single sentence.

## Survey Engine: keeping the LLM reliable
Dynamic and hybrid modes limit the number of AI questions. If the model fails, the Survey Engine asks a ready-made question instead.

## Survey Engine: checking answers
AI checks each answer for abusive or off-topic content, and code checks for answers that are too short. The respondent is asked to try again. After a second off-topic answer, the Survey Engine moves on without using that answer.

## Survey Engine: transformer model
The Survey Engine's GPT models are transformers, not plain feed-forward networks, RNNs or LSTMs. RNNs and LSTMs read text one step at a time and can lose early details, while a transformer uses attention to look at all the words in its input together.

## Survey Engine: technology
The Survey Engine is built with Python and FastAPI, stores responses in SQL Server, uses Celery with Redis for background jobs, and is deployed with Docker on Ubuntu.
