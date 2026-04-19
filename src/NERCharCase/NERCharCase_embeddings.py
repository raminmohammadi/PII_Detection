from dataclasses import dataclass

@dataclass
class CaseEmbedding:
    pad_char: str = 'PAD'
    oov_char: str = 'UNK'
    Slength: int = 512

    def __post_init__(self):
        
        self.case2Idx = {self.pad_char:0, 'numeric': 1, 'allLower':2, 'allUpper':3, 'initialUpper':4,
                         'mainly_numeric':5, 'contains_digit': 6, self.oov_char:7}
        
    def get_case_embedding(self, data):
        """data is passed as a list of text or list of lists containig words of each text"""
        
        return [self._get_text_casing(txt) for txt in data]

    def _get_text_casing(self, txt):

        if type(txt) == str:
            txt = txt.split()

        txt_casing = [self._get_word_casing(word) for word in txt]

        if self.Slength:
            txt_casing += [self.case2Idx[self.pad_char]] * (self.Slength - len(txt_casing))

        return txt_casing[:self.Slength]
    
    def _get_word_casing(self, word):
        """
        get casing of each word

        """
        
        digit_ratio_ = sum(w_.isdigit() for w_ in word) / len(word)

        if word.isdigit(): #Is a digit
            word_case = 'numeric'

        elif digit_ratio_ > 0.5:
            word_case = 'mainly_numeric'

        elif word.islower(): #All lower case
            word_case = 'allLower'

        elif word.isupper(): #All upper case
            word_case = 'allUpper'

        elif word[0].isupper(): #is a title, initial char upper, then all lower
            word_case = 'initialUpper'

        elif digit_ratio_ > 0:
            word_case = 'contains_digit'

        else:
            word_case = self.oov_char

        return self.case2Idx[word_case]
        
@dataclass
class CharEmbedding:

    pad_char: str = 'PAD'
    oov_char: str = 'UNK'
    Wlength: int = 24
    
    def __post_init__(self):

        self.char2Idx = self._create_char2Idx_dict()

    def get_char_embedding(self,
                           word: str):
        """Creates and returns a character embedding for a word"""

        chars = [*word]
        charIdx = [self.char2Idx[ch] if ch in self.char2Idx.keys() else self.char2Idx[self.oov_char] for ch in chars]

        if len(charIdx) < self.Wlength:
            charIdx += [self.char2Idx[self.pad_char]] * (self.Wlength - len(charIdx))
        
        return charIdx[:self.Wlength]    
        
    def _create_char2Idx_dict(self):
        """Creates and returns a Character-to-Index mapping."""
        
        # chars = " 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,-_()[]{}!?:;#'\"/\\%$`&=*+@^~|><"
        chars = " 0123456789abcdefghijklmnopqrstuvwxyz.,-()[]!?:;#'%$@/"
        char2Idx = {self.pad_char:0,
                    self.oov_char:1}
        char2Idx.update(
            dict(
                zip(list(chars), 
                    list(range(2, len(chars) + 2)))
            )
        )
        
        return char2Idx