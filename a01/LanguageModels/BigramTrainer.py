#  -*- coding: utf-8 -*-
from __future__ import unicode_literals
import faulthandler
faulthandler.enable()
import math
import argparse
import nltk
import os
from collections import defaultdict
import codecs

"""
This file is part of the computer assignments for the course DD2417 Language Engineering at KTH.
Created 2017 by Johan Boye and Patrik Jonell.
"""


class BigramTrainer(object):
    """
    This class constructs a bigram language model from a corpus.
    """

    def process_files(self, f):
        """
        Processes the file f.
        """
        with codecs.open(f, 'r', 'utf-8') as text_file:
            text = reader = text_file.read().encode('utf-8').decode().lower()
        try :
            self.tokens = nltk.word_tokenize(text) 
        except LookupError :
            nltk.download('punkt')
            self.tokens = nltk.word_tokenize(text)
        for token in self.tokens:
            self.process_token(token)


    def process_token(self, token):
        """
        Processes one word in the training corpus, and adjusts the unigram and
        bigram counts.

        :param token: The current word to be processed.
        """
        # YOUR CODE HERE
        #Runs once for every token
        if token not in self.index: #is this word new?
            self.index[token] = self.unique_words #word to ID
            self.word[self.unique_words] = token #store ID to word
            self.unique_words += 1

        current_index = self.index[token] #get the token's ID

        self.unigram_count[current_index] += 1 #increase unigram count

        self.total_words += 1 #increase total words

        #at the start, -1 means no previous word yet
        if self.last_index != -1:
            self.bigram_count[self.last_index][current_index] += 1

        self.last_index = current_index #for the next token, this token will be the previous one

        

    #take everything we have counted and turn it into the list of output lines
    def stats(self):
        """
        Creates a list of rows to print of the language model.
        """
        # YOUR CODE HERE
        rows_to_print = []
        
        #first line: number of unique words and total number of words
        rows_to_print.append(f"{self.unique_words} {self.total_words}")

        #one line per word: id, word, unigram count
        for i in range (self.unique_words):
            rows_to_print.append(f"{i} {self.word[i]} {self.unigram_count[i]}")

        #One line per bigram: first_id, second_id, log
        for first_id in range(self.unique_words):
            for second_id in sorted(self.bigram_count[first_id].keys()):#goes through all second_id that are after first_id
                probability = self.bigram_count[first_id][second_id] / self.unigram_count[first_id]
                log_probability = math.log(probability)
                rows_to_print.append(f"{first_id} {second_id} {log_probability:.15f}")
        
        rows_to_print.append("-1")

        return rows_to_print
    


    def __init__(self):
        """
        Constructor. Processes the file f and builds a language model
        from it.

        :param f: The training file.
        """

        # The mapping from words to identifiers.
        self.index = {}

        # The mapping from identifiers to words.
        self.word = {}

        # An array holding the unigram counts.
        self.unigram_count = defaultdict(int)

        """
        The bigram counts. Since most of these are zero (why?), we store these
        in a hashmap rather than an array to save space (and since it is impossible
        to create such a big array anyway).
        """
        self.bigram_count = defaultdict(lambda: defaultdict(int))

        # The identifier of the previous word processed.
        self.last_index = -1

        # Number of unique words (word forms) in the training corpus.
        self.unique_words = 0

        # The total number of words in the training corpus.
        self.total_words = 0


def main():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='BigramTrainer')
    parser.add_argument('--file', '-f', type=str,  required=True, help='file from which to build the language model')
    parser.add_argument('--destination', '-d', type=str, help='file in which to store the language model')

    arguments = parser.parse_args()

    bigram_trainer = BigramTrainer()

    bigram_trainer.process_files(arguments.file)

    stats = bigram_trainer.stats()
    if arguments.destination:
        with codecs.open(arguments.destination, 'w', 'utf-8' ) as f:
            for row in stats: f.write(row + '\n')
    else:
        for row in stats: print(row)


if __name__ == "__main__":
    main()
