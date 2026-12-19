# Aabitha's personal language model

This project includes a trained, randomly initialized transformer with one causal attention block. All training and inference use local JavaScript and the built-in Node.js library. No pretrained weights, API keys, external AI services, or third party packages are required.

## Files

- `model.js` implements tokenization, attention, the feed forward layer, and backpropagation.
- `train.js` trains the model using Adam and saves the weights.
- `chat.js` runs the interactive chat.
- `data.json` contains the supplied facts and keywords.
- `model.json` contains the trained weights and vocabulary.

## Chat

Install Node.js 18 or newer. Open a terminal in this folder and run

```sh
node chat.js
```

Type a question or keyword. Type `/exit` to quit. You can also pass a question on the command line.

```sh
node chat.js "What is my career goal?"
```

## Train again

Edit `data.json` to add facts and related keywords, then run

```sh
node train.js
```

Training starts with random weights and overwrites `model.json`. Keep a copy of your previous checkpoint if needed. Each fact needs at least one keyword. Keep each keyword and fact short enough to fit the 48 token context.

## How it works

The model learned to generate fact text from keyword inputs. Chat selects a related keyword by word overlap and generates the answer using the trained weights. Words of at least five letters can match with one insertion, deletion, or substitution. No fixed question and answer list is used. The code uses a small English word vocabulary and a single attention head.

The included checkpoint was trained for 120 epochs. Final average training loss was 0.0191. This measures fit to the training examples and does not establish accuracy on new questions. The small dataset and simple keyword matching limit unfamiliar wording, other languages, and questions involving multiple facts. Generated answers can be incorrect. Add varied facts and keywords to improve coverage.
