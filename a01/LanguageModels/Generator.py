import math
import argparse
import codecs
from collections import defaultdict
import random

"""
This file is part of the computer assignments for the course DD2417 Language engineering at KTH.
Created 2018 by Johan Boye and Patrik Jonell.
"""

class Generator(object) :
    """
    This class generates words from a language model.
    """
    def __init__(self):
    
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


    def read_model(self,filename):
        """
        Reads the contents of the language model file into the appropriate data structures.

        :param filename: The name of the language model file.
        :return: <code>true</code> if the entire file could be processed, false otherwise.
        """

        try:
            with open(filename, 'r', encoding='utf-8') as f:
                #read the first line of the file
                self.unique_words, self.total_words = map(int, f.readline().strip().split(' '))
                # YOUR CODE HERE
                for _ in range(self.unique_words):
                    line = f.readline().strip() #read one vocabulary and remove the newline
                    idx, word, count = line.split(' ') #split into 3 parts
                    idx = int(idx) #convert to integer
                    count = int(count) #convert into integer

                    self.index[word] = idx #store mapping from word to ID
                    self.word[idx] = word #store mapping from index to word
                    self.unigram_count[idx] = count #store how many times that word occured

                #read the bigram probability lines until -1
                for line in f: #the rest of the file
                    line = line.strip() #remove new line and extra spaces
                    if line == "-1":
                        break

                    first_id, second_id, log_prob = line.split(' ') #split into 3 parts
                    first_id = int(first_id) #convert to integer
                    second_id = int(second_id) #convert to integer
                    log_prob = float(log_prob) #convert to a decimals 

                    self.bigram_prob[first_id][second_id] = log_prob
 
                return True
            
        except IOError:
            print("Couldn't find bigram probabilities file {}".format(filename))
            return False

    def generate(self, w, n):
        """
        Generates and prints n words, starting with the word w, and sampling from the distribution
        of the language model.
        """ 
        # YOUR CODE HERE
        if w not in self.index: #if missing 
            current_index = random.choice(list(self.word.keys())) #pick a random word ID
        else:
            current_index = self.index[w]

        print(self.word[current_index], end=' ')

        for _ in range(n - 1):
            if current_index in self.bigram_prob and len(self.bigram_prob[current_index]) > 0: #does this current word have at least one possible next word
                candidates = [] #possible next words
                probabilities = []

                #go through all stored next-word options for the current word
                for next_index, log_prob in self.bigram_prob[current_index].items():
                    candidates.append(next_index) #add the next word ID to the list
                    probabilities.append(math.exp(log_prob)) #store the ordinary prob

                current_index = random.choices(candidates, weights=probabilities, k=1)[0] #pick the word with highest probability, but random
            else:
                #No outgoing bigram, choose any word uniformly at random
                current_index = random.choice(list(self.word.keys()))

            print(self.word[current_index], end=' ')

        print()


def main():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='BigramTester')
    parser.add_argument('--file', '-f', type=str,  required=True, help='file with language model')
    parser.add_argument('--start', '-s', type=str, required=True, help='starting word')
    parser.add_argument('--number_of_words', '-n', type=int, default=100)

    arguments = parser.parse_args()

    generator = Generator()
    generator.read_model(arguments.file)
    generator.generate(arguments.start,arguments.number_of_words)

if __name__ == "__main__":
    main()
