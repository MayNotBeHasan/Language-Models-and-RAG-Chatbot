# Dataset sources

## Character language model

Jane Austen, *Pride and Prejudice*, first published in 1813.
The text is from [Project Gutenberg eBook 1342](https://www.gutenberg.org/ebooks/1342),
which includes the 1894 George Allen edition. The novel is in the public domain
in the United States. Check the applicable rules in your location.

The training file contains the novel's chapters I–III. The validation file contains
chapter IV. Illustration markers were removed and whitespace was normalized.
The [Gutenberg license](GUTENBERG-LICENSE.txt) accompanies these excerpts.
The vocabulary is learned from the training split only.

## Policy documents

The 61 PDFs in `company-pdfs/` are original, fictional policies created for this
project. Northstar Learning is a teaching example. These documents do not describe
an actual company's policies. Each file has a stable document ID and one page.
