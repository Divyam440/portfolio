# AI Document-to-Presentation Generator

## Presentation Generator: overview
The AI Document-to-Presentation Generator turns survey data and documents into presentation-ready PowerPoint (PPTX) decks. It accepts formats including PDF, DOCX, JSON, CSV and Excel, and can also export PDF, PNG and Excel reports.

## Presentation Generator: two paths for input
Survey data is analyzed for charts and written insights. Long documents such as PDF and DOCX files are split into titled sections and bullet points by rules in code, so their content is not treated as survey data.

## Presentation Generator: AI models
The Presentation Generator uses OpenAI GPT models, with GPT-4o mini as the default, to write insights and summaries. GPT models are transformers. It uses ready-made models and does not train its own.

## Presentation Generator: specialized agents
The work is divided among specialized agents, including ones for data analysis, planning, insights, visualization, slide design and quality checks.

## Presentation Generator: how it reduces wrong facts
Key figures are calculated in code from the full data, and the AI model receives those calculated findings instead of raw survey rows. Code then checks the generated text against the calculated figures and removes claims they do not support.

## Presentation Generator: layout engine
Layout code calculates positions and spacing, and detects and fixes text overflow and overlapping items, so slides stay readable.

## Presentation Generator: RAG
The Presentation Generator does not use RAG to write slides. Embeddings are used in the related reporting module to find similar report versions.

## Presentation Generator: technology
The Presentation Generator is built with Python, FastAPI and python-pptx, with SQL Server for data and Celery with Redis for background jobs. It is containerized with Docker.
