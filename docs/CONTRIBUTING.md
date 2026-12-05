# Contributing to PEFT

I appreciate your interest in contributing to `PEFT`!. I aim to come up with a better name for this soon enough. This document highlights the guidelines for contributing to the project. 

## Getting Started

Before making a contribution, please ensure you have read and understood the following:
- **README.md**: This file outlines instructions for getting started with the model. Ensure you get the model running on your local system: run `pytest`, then `peftkit-train` on a small labelled dataset (see README.md for the folder layout). 

**NOTE**: `sample_data/test` holds unlabelled images (a single folder), so it can be used with `peftkit-predict` but not for training, which needs at least 2 class folders.

- The model isn't suited to a specific type of images, but if you do encounter any problems with your dataset, open a clearly stated issue. 
- If you are using multiple image dataset, and find the it  works better on a specific type of dataset, write a new file named 'datasets.md' within this directory and describe the nature of datasets used and the performance comparision appropriately.  

## How To Contribute

1. Create a new branch. Ensure a descriptive branch name that is in line with what your trying to accomplish.
2. Commit your changes. Follow a simple and a concise description. 
3. Push your committed changes to your forked repositry.
4. Publish a PR by providing a clean title and a precise description of your changes.

Reporting bugs, suggestions, enhancements, and new features or improve documentation is appreciated.  

## Reporting Bugs

- **Reporting Bugs**: If you encounter any bugs, please open an issue. Be sure to provide a clear and concise description of the bug. Include relavant screenshots if necessary.

## Features

- **Adding new features**: if you have relavant improvements - explain the feature, provide use cases and disccuss the potential implementation of the proposed features to the exsisting structure. Please follow good practices whilst doing so.

## Issues

If you encounter any issues, open an issue in the repository with a detailed description of the problem. 

## Code of Conduct
This repository is aimed at creating an inclusive environment for all contributors to come. Please be respectful with a collaborative mindset toward each contributor.

Thank you for contributing. Happy coding!!
