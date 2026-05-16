#  -*- coding: utf-8 -*-
import math
import argparse
import nltk
import codecs
from collections import defaultdict

"""
This file is part of the computer assignments for the course DD2417 Language engineering at KTH.
Created 2017 by Johan Boye and Patrik Jonell.
"""

class BigramTester(object):
    def __init__(self):
        """
        This class reads a language model file and a test file, and computes
        the entropy of the latter. 
        """
        # The mapping from words to identifiers.
        self.index = {}

        # The mapping from identifiers to words.
        self.word = {}

        # An array holding the unigram counts.
        self.unigram_count = {}

        # The bigram log-probabilities.
        self.bigram_prob = defaultdict(dict)

        # Number of unique words (word forms) in the training corpus.
        self.unique_words = 0

        # The total number of words in the training corpus.
        self.total_words = 0

        # The average log-probability (= the estimation of the entropy) of the test corpus.
        self.logProb = 0

        # The identifier of the previous word processed in the test corpus. Is -1 if the last word was unknown.
        self.last_index = -1

        # The fraction of the probability mass given to unknown words.
        self.lambda3 = 0.000001

        # The fraction of the probability mass given to unigram probabilities.
        self.lambda2 = 0.01 - self.lambda3

        # The fraction of the probability mass given to bigram probabilities.
        self.lambda1 = 0.99

        # The number of words processed in the test corpus.
        self.test_words_processed = 0


    def read_model(self, filename):
        """
        Reads the contents of the language model file into the appropriate data structures.

        :param filename: The name of the language model file.
        :return: True if the entire file could be processed, False otherwise.
        """

        try:
            with open(filename, 'r', encoding='utf-8') as f:
                self.unique_words, self.total_words = map(int, f.readline().strip().split(' '))
                # YOUR CODE HERE
                #Read vocabulary line
                for _ in range(self.unique_words):
                    line = f.readline().strip()
                    idx, word, count = line.split(' ')
                    idx = int(idx)
                    count = int(count)

                    self.index[word] = idx
                    self.word[idx] = word
                    self.unigram_count[idx] = count

                #Read bigram log-probabilities until -1
                for line in f:
                    line = line.strip()
                    if line == "-1":
                        break

                    first_id, second_id, log_prob = line.split(' ')
                    first_id = int(first_id)
                    second_id = int(second_id)
                    log_prob = float(log_prob)

                    self.bigram_prob[first_id][second_id] = log_prob

                return True
        except IOError:
            print("Couldn't find bigram probabilities file {}".format(filename))
            return False


    def compute_entropy_cumulatively(self, word):
        # YOUR CODE HERE
        #Get current word index, or -1 if unknown
        if word in self.index:
            current_index = self.index[word]
        else:
            current_index = -1

        #Unigram probability P(w_i)
        unigram_p = 0.0
        if current_index != -1:
            unigram_p = self.unigram_count[current_index] / self.total_words

        #Bigram probability P(w_i | w_i-1)
        bigram_p = 0.0
        if self.last_index != -1 and current_index != -1:
            if current_index in self.bigram_prob[self.last_index]:
                bigram_p = math.exp(self.bigram_prob[self.last_index][current_index])

        #Interpolated probability
        prob = self.lambda1 * bigram_p + self.lambda2 * unigram_p + self.lambda3

        #Update number of processed words
        self.test_words_processed += 1

        #Update running average entropy
        # new_avg = ((old_avg * (n-1)) + (-log(prob))) / n
        self.logProb = ((self.logProb * (self.test_words_processed - 1)) + (-math.log(prob))) / self.test_words_processed

        #current word becomes previous word for the next step
        self.last_index = current_index

    def process_test_file(self, test_filename):
        """
        <p>Reads and processes the test file one word at a time. </p>

        :param test_filename: The name of the test corpus file.
        :return: <code>true</code> if the entire file could be processed, false otherwise.
        """
        try:
            with open(test_filename, 'r', encoding='utf-8') as f:
                self.tokens = nltk.word_tokenize(f.read().lower()) 
                for token in self.tokens:
                    self.compute_entropy_cumulatively(token)
            return True
        except IOError:
            print('Error reading testfile')
            return False


def main():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='BigramTester')
    parser.add_argument('--file', '-f', type=str,  required=True, help='file with language model')
    parser.add_argument('--test_corpus', '-t', type=str, required=True, help='test corpus')

    arguments = parser.parse_args()

    bigram_tester = BigramTester()
    bigram_tester.read_model(arguments.file)
    bigram_tester.process_test_file(arguments.test_corpus)
    print('Read {0:d} words. Estimated entropy: {1:.2f}'.format(bigram_tester.test_words_processed, bigram_tester.logProb))

if __name__ == "__main__":
    main()
