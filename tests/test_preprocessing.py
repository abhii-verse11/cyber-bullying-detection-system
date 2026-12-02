import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing import clean_text

def test_lowercase_and_url_removal():
    assert clean_text("HELLO https://example.com") == "hello"

def test_negation_is_preserved():
    assert "not" in clean_text("I do not like this")

def test_mentions_and_repeated_spaces():
    assert clean_text("Hi   @person   there!") == "hi there"

def test_repeated_letters_are_normalized():
    assert clean_text("sooooo good") == "soo good"
