# Dynamic AI Survey Engine

## Survey Engine: overview
The Dynamic AI Survey Engine generates the next question in real time from the respondent's previous answers, instead of asking everyone the same fixed questions.

## Survey Engine: LLM and prompt engineering
Divyam used LLM integration and prompt engineering to choose the next question. Branching logic maps each answer to a limited set of possible next questions.

## Survey Engine: keeping the LLM reliable
Divyam constrained the LLM to a predefined decision script and question bank rather than open-ended generation. This balances personalization with consistency across survey sessions.

## Survey Engine: transformer model
The Survey Engine's LLM is a transformer model, not a plain feed-forward network, RNN or LSTM. RNNs and LSTMs read text one step at a time and can lose early details, while a transformer uses attention to look at all the earlier answers in its context together.

## Survey Engine: technology
The Survey Engine is built in Python, stores responses in SQL Server, and runs in production with Docker on Ubuntu.
