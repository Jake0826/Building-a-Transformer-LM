# CS336 Assignment 1 Writeup

## unicode1

a) chr(0) returns the NULL unicode character, which Python displays as '\x00'

b) The Python printed representation, print(chr(0)), displays chr(0) as invisible, while its string representation breaks it down into 6 characters, ["'", '\\', 'x', '0', '0', "'"] (or '\x00')

c) print("this is a test" + chr(0) + "string") would look identical to print("this is a teststring"), but they are not equivalent and compare unequal since the first example includes the NULL character, which print() hides.

## unicode2

a) 98% of the webpages use UTF 8 encoding, so for training it might be easier to just use the encoding that your data comes in, instead of having to convert to a new encoding.  Tokenizers use the BPE algorithm, which merge the most common bytes together. In UTF 32, every character from a space to 'A' uses 4 bytes, causing the initial BPE merges to not really add any new information to the data; just remove extra memory.

b) This only works for characters that can be described by a singular UTF 8 byte. For example, this functions works perfect for encoded 'Hello' because each of the 5 characters have 1 byte. On the other hand, encoded "שלום" breaks since its letters are multi byte. Specifically, the function breaks down into an error because it attempts to read each multi byte character as a sequence of seperate characters, despite leading with a 1, indicating it must be part of a multi byte sequence. 


c) bytes([200, 200]). Since 200's 8 bit encoding starts with 11, 200 must be the start of a multibyte unicode character and be followed by a byte starting with 10, which represents the continuation of a mutlibyte character.


