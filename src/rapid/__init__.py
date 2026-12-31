import logging

# Library convention: RAPID's modules log, but only the programs (RAPID.main,
# FalseTagFinder.main) decide where the messages go (see modules/run_logging.py).
# The NullHandler keeps Python from printing RAPID warnings on its own when RAPID
# is imported as a library by someone who has not configured logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
