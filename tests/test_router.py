"""Router unit tests. No model and no database."""

from app.agent.router import general_refusal, route_question


def test_resume_topics():
    assert route_question("Where did you go to college?") == "resume"
    assert route_question("What are your skills?") == "resume"
    assert route_question("Tell me about your work at Infosys") == "resume"
    assert route_question("What projects have you built?") == "resume"
    assert route_question("Which certifications do you have?") == "resume"


def test_off_resume_topics():
    assert route_question("Hello") == "general"
    assert route_question("How are you?") == "general"
    assert route_question("What's the weather today?") == "general"
    assert route_question("Tell me a joke") == "general"
    assert route_question("What is the capital of France?") == "general"
    assert route_question("What is 2 + 2?") == "general"


def test_resume_wins_when_mixed_with_a_greeting():
    assert route_question("Hi, what are your skills?") == "resume"


def test_general_refusal_does_not_answer_the_question():
    text = general_refusal("Pranay")
    assert "Pranay" in text
    assert "resume" in text
    assert "sunny" not in text
    assert "punchline" not in text
