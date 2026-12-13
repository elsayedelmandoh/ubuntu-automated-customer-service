# Ubuntu Automated Customer Service

## Table of Contents
1. [Introduction](#introduction)
2. [Data Acquisition and Preprocessing](#data-acquisition-and-preprocessing)
3. [Model Development](#model-development)
4. [Training, Validation, and Testing](#training-validation-and-testing)
5. [Chatbot Integration](#chatbot-integration)
6. [Evaluation and Testing](#evaluation-and-testing)
7. [Iteration and Improvement](#iteration-and-improvement)
8. [Fine-Tuning GPT-2](#fine-tuning-gpt-2)
9. [Contributing](#contributing)
10. [Author](#author)

## Introduction
This repository contains an implementation of a Transformer-based model and fine-tuned GPT-2 for an automated customer service chatbot using the Ubuntu Dialogue Corpus. The Transformer notebook includes data preprocessing with NLTK, model architecture design, and training using TensorFlow, while the GPT-2 notebook emphasizes data preparation, fine-tuning, and saving the enhanced model using Transformers for improved conversational performance.


## Data Acquisition and Preprocessing
- **Load and preprocess data**: Load the Ubuntu Dialogue Corpus and clean the text.
- **Clean and tokenize text**: Apply text preprocessing techniques and tokenize the text.
- **Prepare input and target sequences for model training**: Format the data for training the model.

## Model Development
- **Define Transformer model architecture**: Include Encoder and Decoder components.
- **Implement attention mechanisms and other components**: Ensure the model utilizes effective attention mechanisms.

## Training, Validation, and Testing
- **Train the model**: Train the Transformer model on the preprocessed data.
- **Validate and test the model**: Evaluate the model's performance using validation and test sets.

## Chatbot Integration
- **Integrate the trained model into a chatbot application**: Build a functional chatbot using the trained model.

## Evaluation and Testing
- **Evaluate the chatbot's performance**: Assess how well the chatbot performs on test data.
- **Refine and improve the model**: Use feedback to enhance the model's accuracy and functionality.

## Iteration and Improvement
- **Ongoing improvements**: Continuously update and improve the chatbot's performance and features.

## Fine-Tuning GPT-2

This section describes how to fine-tune the GPT-2 model on the Ubuntu Dialogue Corpus.

### Fine-Tuning Notebook

The fine-tuning notebook includes the following steps:

1. **Setup and Installation**: Install necessary libraries (`transformers`, `datasets`).
2. **Load and Preprocess Data**: Load the dataset and apply preprocessing steps such as cleaning and tokenization.
3. **Prepare Your Dataset**: Convert the dataset into the format required for training GPT-2.
4. **Fine-Tune**: Train GPT-2 on the preprocessed data.
5. **Save the Fine-Tuned Model**: Save the model and tokenizer after fine-tuning.


## Results: a shortened LoRA fine-tune of GPT-2 small

The numbers below come from one run on the public data described here, not from the notebooks' original training.

- **Data**: Ubuntu Dialogue Corpus v2 (Lowe et al., 2015), ranking release, public Hugging Face mirror `rojagtap/ubuntu_dialogs_corpus`. The first 30 MB of `train.csv` gives 56,832 complete rows; rows whose reply is under three words are dropped, leaving 48,225 for training and 1,371 held out and never trained on.
- **Model**: GPT-2 small (124M) with a LoRA adapter, r=8, alpha=16, applied to every block's `attn.c_attn` and `attn.c_proj`. The base weights stay frozen: 442,368 trainable parameters. 160-token blocks, Adam at 1e-3, batch 3, one CPU core, 1.2 seconds per step.
- **Run**: 749 steps, 2,247 examples, 359,520 tokens, about 4.7% of a single pass over the training rows.
- **Loss**: held-out cross-entropy 4.8245 to 4.3958 nats per token. Training loss, as a 25-step mean, 4.56 to 4.31.

![GPT-2 LoRA fine-tune on Ubuntu dialogues](images/fig-0328-ubuntu-gpt2-loss.png)

Training loss per step and its 25-step mean, with held-out cross-entropy measured at 24 points on rows never trained on. This figure is also on the project's card on [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/).

### Sample replies

Six replies were sampled from held-out dialogues. Some answer the question that was asked; at least one is wrong, proposing `dpkg-rebase` as the fix for a broken apt install. The wrong replies are kept in this note rather than dropped.

### What it does not show

This is a shortened run: 749 steps, about 4.7% of one pass over the training rows, on one CPU core. It is not a reproduction of the notebooks' full training, and the loss curve is not a claim about the model's final quality. The held-out points are 24 measurements on the 1,371 rows kept out of training, not a benchmark against other models. No human evaluation of the replies was done.

## Contributing

Contributions are welcome! If you have suggestions, improvements, or additional content to contribute, feel free to open issues, submit pull requests, or provide feedback. 

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
