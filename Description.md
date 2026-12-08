**MUSIC GENRE CLASSIFICATION PROJECT**



This project uses machine learning to classify audio files in different music genres. The model is trained using audio data from the GTZAN Music Genre Classification Datset. 



**GTZAN Dataset:**

https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification



The dataset contains 1,000 audio tracks across ten genres with 100 tracks per genre. The genres include:

&#x09;- Blues

&#x09;- Classical

&#x09;- Country

&#x09;- Disco

&#x09;- Hip-Hop

&#x09;- Jazz

&#x09;- Metal

&#x09;- Pop

&#x09;- Reggae

&#x09;- Rock



**Project Files:**



AST\_ExtFeat.py:

Extracts audio features from the dataset using the AST model.



AST\_train.py:

Implements the MLP classifier from the reference paper.



AST\_train\_new.py:

Implements our original classifier.



AST\_train\_new\_with\_update.py:

Implements our classifier with an additional update.



AST\_train\_update\_and\_higher\_patience.py:

Implements our updated classifier with a higher patience level

during training.



wandb folder:

Contains output logs from our experiments, including training

and evaluation results.



**How to Use:**

1. Download the GTZAN Music Genre Classification Dataset from Kaggle.



2\. Extract the dataset files.



3\. Run AST\_ExtFeat.py to extract audio features from the dataset.



4\. Train and evaluate the model using one of the classifier scripts:



&#x09;- AST\_train.py



&#x09;- AST\_train\_new.py



&#x09;- AST\_train\_new\_with\_update.py



&#x09;- AST\_train\_update\_and\_higher\_patience.py



5\. Review the experiment output logs stored in the wandb folder.

