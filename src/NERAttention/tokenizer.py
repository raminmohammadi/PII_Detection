import re
import json
import numpy as np


class TokenSplitterBase():

    def __init__(self):
        pass

    def __call__(self, text) -> (str, int, int):
        pass


class WhitespaceTokenSplitter(TokenSplitterBase):

    def __init__(self):
        self.whitespace_pattern = re.compile(r'\w+(?:[-_]\w+)*|\S')
    
    def __call__(self, text):
        for match in self.whitespace_pattern.finditer(text):
            token = "▁" + match.group()
            yield token, match.start(), match.end()


class WordsSplitter(TokenSplitterBase):

    def __init__(self, splitter_type='whitespace'):
        if splitter_type == 'whitespace':
            self.splitter = WhitespaceTokenSplitter()
        else:
            raise ValueError(f"{splitter_type} is not implemented, choose between 'whitespace'")
    
    def __call__(self, text):
        for token in self.splitter(text):
            yield token


class WordPieceTokenizer:

    def __init__(self):
        self.vocab = json.load(open("vocab.json", "r"))
        self.cls_token = '[CLS]'
        self.sep_token = '[SEP]'
        self.pad_token = '[PAD]'
        self.unk_token = '[UNK]'
        self.ent_token = '[ENT]'
        self.vocab[self.ent_token] = 30000
        self.ids_to_vocab = {v:k for k, v in self.vocab.items()}
        self.special_token_ids = [self.vocab[self.cls_token], self.vocab[self.sep_token],
                              self.vocab[self.pad_token], self.vocab[self.unk_token], self.vocab[self.ent_token]]
    
    def encode(self, words):
        words_tokens = []
        for word in words:
            tokens = []
            while len(word) > 0:
                i = len(word)
                while i > 1 and word[:i] not in self.vocab:
                    i -= 1
                if i == 0:
                    if word.replace("▁", "") in self.vocab:
                        tokens.extend([word.replace("▁", "")])
                        break
                    else:
                        tokens.extend(["[UNK]"])
                        break
                if word[:i] == '▁':
                    tokens.append("▁")
                    word = word[i:]
                else:
                    tokens.append(word[:i])
                    word = word[i:]
            words_tokens.append(tokens)
        return words_tokens
        
    def decode(self, token_ids, skip_special_tokens = True): 
        if skip_special_tokens:
            return [self.ids_to_vocab.get(token_id) for token_id in token_ids if token_id not in self.special_token_ids]
        return [self.ids_to_vocab.get(token_id) for token_id in token_ids]

    def encode_sentence(self, text):
        pre_encoding_tokens = [f"▁{w}" for w in text.split()]
        tokens = self.encode(pre_encoding_tokens)
        return tokens

    # Step 3: Convert tokens to token IDs using the ALBERT vocabulary
    def tokens_to_ids(self, tokens):
        unk_token_id = self.vocab.get('[UNK]', 1)  # Default to 1 for unknown token if '[UNK]' is missing
        return [[self.vocab.get(t, unk_token_id) for t in token] for token in tokens]  # Use [UNK] for unknown tokens

    # Step 4: Preprocess multiple sentences and pad to the size of the largest text
    def preprocess_sentences(self, texts, max_length=None):
        # Encode all sentences
        encoded_sentences = [self.encode_sentence(text) for text in texts]
        # Get max sentence length
        if max_length is None:
            max_length = len([t for token in encoded_sentences[0] for t in token]) + 2 # +2 for [CLS] and [SEP]
        
        cls_token_id = self.vocab.get('[CLS]', 2)
        sep_token_id = self.vocab.get('[SEP]', 3)
        pad_token_id = self.vocab.get('[PAD]', 0)
        
        input_ids = []
        attention_masks = []
        
        for sentence in encoded_sentences:
            # Convert tokens to IDs
            token_ids = [[cls_token_id]] + self.tokens_to_ids(sentence) + [[sep_token_id]]

            len_token_ids = len([t for token in token_ids for t in token])
            
            # Create attention mask (1 for tokens, 0 for padding)
            attention_mask = [1] * len_token_ids + [0] * (max_length - len_token_ids)
            
            # Pad or truncate each sentence
            if len(token_ids) > max_length:
                token_ids = token_ids[:max_length]
                print('here')
            else:
                token_ids += [[pad_token_id]] * (max_length - len(token_ids))  # Padding
                        
            input_ids.append(token_ids)
            attention_masks.append(attention_mask[:max_length])  # Ensure attention mask has the same size
        
        return {"input_ids":input_ids, "attention_masks":attention_masks}
