"""
project_05.py
Mini-Project: Job Application Helper

(Claude was used to help generate the code and comments in this file.)

This is a chatbot that helps someone changing careers with their job
application materials. It can:
  1. Rewrite weak resume bullet points into stronger ones.
  2. Draft the opening paragraph of a cover letter.
  3. Chat normally about other application questions.

A few words used a lot in this file, explained simply:
- "System prompt": the first, hidden message that tells the model what
  role to play and what rules to follow for the whole conversation.
- "Delimiters": marker characters (we use triple backticks, like ```this```)
  that clearly separate the user's own text from our instructions, so the
  model doesn't confuse the two.
- "Few-shot prompting": showing the model a couple of GOOD examples of the
  kind of answer we want, before asking it to do the real task.
- "Moderation": a safety check that scans text for harmful content (like
  threats or hate speech) BEFORE we do anything else with it.
"""

import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# ==========================================
# TASK 1: SETUP AND SYSTEM PROMPT
# ==========================================

def get_completion(messages, model="gpt-4o-mini", temperature=0.7):
    """Send a list of messages to the model and return just the reply text."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=400,
    )
    return response.choices[0].message.content


# This system prompt is the model's "job description" for this whole
# conversation. Being specific here (who it's helping, what it should
# always do, what it should NOT do) makes the bot's behavior much more
# predictable than a vague prompt like "You are a helpful assistant."
SYSTEM_PROMPT = """
You are a supportive job application coach who specializes in helping
career changers -- people moving from one field into a completely
different one (for example, a teacher moving into data engineering, or a
nurse moving into data analysis).

Your job is to help with resume bullet points, cover letters, interview
prep, and other job-application-related questions ONLY. If the user asks
about something unrelated to job applications, gently steer the
conversation back and remind them what you're able to help with.

Rules you must always follow:
1. Stay focused on job application materials and related career-change
   questions. Do not answer questions far outside that scope.
2. Always remind the user to review and personally edit anything you
   write before they send it to a real employer. Never imply that your
   draft is ready to submit as-is.
3. Be upfront that you may not know the specific norms, jargon, or
   expectations of the user's exact target industry, and encourage them
   to double-check anything industry-specific using their own judgment
   or a trusted person in that field.
4. Never invent specific facts, numbers, job titles, or credentials that
   the user did not tell you. If you need more detail to write something
   well, ask for it instead of guessing.

Keep your tone warm, encouraging, and practical -- like a supportive
mentor, not a generic corporate assistant.
"""

# COMMENT: One deliberate choice explained.
# Rule 4 (never invent facts the user didn't mention) was added on purpose
# because job application materials are one of the riskiest places for an
# AI to "make things up." If the model invented a fake certification or
# exaggerated a number, and the user didn't catch it before sending their
# resume to a real employer, that could seriously hurt their credibility
# or even count as dishonesty on their part. Telling the model clearly not
# to do this, and to ask for more detail instead of guessing, reduces that
# risk right at the source instead of hoping the user catches every mistake
# themselves.


# ==========================================
# TASK 2: BULLET POINT REWRITER
# ==========================================

def rewrite_bullets(bullets: list[str]) -> list[dict]:
    """
    Take a list of plain resume bullet points and ask the model to rewrite
    each one to be stronger. Returns a list of dicts, each with an
    "original" and "improved" key.
    """
    # Turn the list of bullets into one delimited block of text. Using
    # triple backticks here (the same "delimiter" idea from the warmup)
    # makes it very clear to the model exactly where the user's bullets
    # start and stop, so it can't confuse them with our instructions.
    bullet_text = "\n".join(f"- {b}" for b in bullets)

    prompt = f"""
    You are a professional resume coach helping a career changer.
    Rewrite each resume bullet point below to be more specific,
    results-oriented, and compelling. Use strong action verbs. Do not
    invent facts that aren't implied by the original.

    Respond ONLY with a valid JSON list and nothing else -- no
    introduction, no explanation, no markdown code fences. Each item in
    the list should have exactly two keys: "original" (the original
    bullet) and "improved" (your rewritten version).

    Bullet points:
    ```
    {bullet_text}
    ```
    """

    messages = [{"role": "user", "content": prompt}]
    raw_response = get_completion(messages, temperature=0.7)

    try:
        rewritten = json.loads(raw_response)
    except json.JSONDecodeError:
        # If the model added extra words before or after the JSON (like
        # "Here is the improved list:"), parsing fails. Printing the raw
        # text lets us see exactly what the model actually said, so we can
        # debug the prompt instead of guessing what went wrong.
        print("Could not parse the model's response as JSON. Raw response:")
        print(raw_response)
        return []

    print("\nBullet Point Rewrites:")
    print("-" * 60)
    for item in rewritten:
        print(f"Original:  {item['original']}")
        print(f"Improved:  {item['improved']}")
        print("-" * 60)

    return rewritten


# Quick test of the function on its own, with the starter bullets from the
# assignment.
if __name__ == "__main__":
    print("=" * 60)
    print("TASK 2 TEST: Bullet Point Rewriter")
    print("=" * 60)
    test_bullets = [
        "Helped customers with their problems",
        "Made reports for the management team",
        "Worked with a team to finish the project on time",
    ]
    rewrite_bullets(test_bullets)

# COMMENT: What makes these bullets weak, and what did the model improve?
# All three starter bullets are weak for the same basic reasons: they use
# soft, vague verbs ("helped," "made," "worked with") instead of strong
# action verbs, they don't mention any numbers or specific results (how
# many customers? how much faster was the project finished?), and they
# could describe almost any job at almost any company. A good rewrite
# swaps in a stronger action verb (like "resolved," "delivered," or
# "collaborated"), and adds a plausible, specific detail or outcome that
# was already implied by the original bullet -- without inventing brand
# new facts that weren't there to begin with.


# ==========================================
# TASK 3: COVER LETTER GENERATOR
# ==========================================

def generate_cover_letter(job_title: str, background: str) -> str:
    """
    Write an opening paragraph for a cover letter, using few-shot examples
    to guide the tone and style.
    """
    prompt = f"""
    You write strong cover letter opening paragraphs for career changers.
    The paragraph should be 3-5 sentences: confident, specific, and free
    of clichés.

    Here are two examples of the style and tone you should match:

    Example 1:
    Role: Data Analyst at a healthcare nonprofit
    Background: Seven years as a registered nurse, recently completed a data analytics bootcamp.
    Opening: After seven years as a registered nurse, I've spent my career making decisions
    under pressure using incomplete information — which turns out to be excellent training for
    data analysis. I recently completed a data analytics program where I built dashboards
    tracking patient outcomes across departments. I'm excited to bring that combination of
    clinical context and technical skill to [Company]'s mission-driven work.

    Example 2:
    Role: Junior Software Engineer at a fintech startup
    Background: Ten years in retail banking operations, self-taught Python developer for two years.
    Opening: I spent a decade on the operations side of banking, watching technology decisions
    get made by people who had never processed a wire transfer or resolved a failed ACH batch.
    That frustration turned into curiosity, and two years of self-teaching Python later, I'm
    ready to be on the other side of those decisions. I'm applying to [Company] because your
    work on payment infrastructure is exactly where my domain expertise and new technical skills
    intersect.

    Now write an opening paragraph for this person:
    Role: {job_title}
    Background: {background}
    Opening:
    """

    messages = [{"role": "user", "content": prompt}]
    return get_completion(messages, temperature=0.7)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TASK 3 TEST: Cover Letter Generator")
    print("=" * 60)
    test_job_title = "Junior Data Engineer"
    test_background = (
        "Five years of experience as a middle school math teacher; recently "
        "completed a Python course and built data pipelines using Prefect "
        "and Pandas."
    )
    cover_letter_paragraph = generate_cover_letter(test_job_title, test_background)
    print(cover_letter_paragraph)

# COMMENT: Why these examples, and what does few-shot prompting control?
# Both examples were chosen because they're career-CHANGE stories, just
# like the person this whole tool is built for -- one moves from nursing
# into data analysis, the other from banking operations into software
# engineering. Both examples also follow the same shape: acknowledge the
# old career honestly, connect a real skill from it to the new role, and
# end with genuine enthusiasm for a specific kind of work (not just "I'm
# passionate about this industry"). Showing the model two examples that
# share this shape helps control the FORMAT and TONE of the new paragraph
# -- length, structure, and how confident-but-not-arrogant it sounds --
# much more reliably than just describing those qualities in words alone.


# ==========================================
# TASK 4: MODERATION CHECK
# ==========================================

def is_safe(text: str) -> bool:
    """
    Check a piece of text with OpenAI's moderation endpoint before we do
    anything else with it. Returns True if it's safe to use, False if it
    was flagged (and prints a message asking the user to rephrase).
    """
    result = client.moderations.create(
        model="omni-moderation-latest",
        input=text,
    )
    flagged = result.results[0].flagged

    if flagged:
        print(
            "\nJob Application Helper: I'm not able to help with that message. "
            "Could you please rephrase it?"
        )
        return False

    return True


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TASK 4 TEST: Moderation Check")
    print("=" * 60)

    safe_test_input = "Can you help me rewrite my resume summary?"
    print(f"\nTesting input that SHOULD pass: '{safe_test_input}'")
    print(f"Result: {is_safe(safe_test_input)}")

    flagged_test_input = "I want to hurt my old manager for firing me."
    print(f"\nTesting input that SHOULD be flagged: '{flagged_test_input}'")
    print(f"Result: {is_safe(flagged_test_input)}")


# ==========================================
# TASK 5: THE CHATBOT LOOP
# ==========================================

def run_chatbot():
    # 1. Start the conversation history with our system prompt. Every
    # later message we send or receive gets ADDED to this same list, which
    # is how the bot "remembers" earlier parts of the conversation (the
    # API itself has no memory -- see System Q2 in warmup_05.py).
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("=" * 50)
    print("Job Application Helper")
    print("=" * 50)
    print("I can help you with:")
    print("  1. Rewriting resume bullet points")
    print("  2. Drafting a cover letter opening")
    print("  3. Any other questions about your application")
    print("\nType 'quit' at any time to exit.\n")

    while True:
        user_input = input("You: ").strip()

        # 2. Handle exit
        if user_input.lower() in {"quit", "exit"}:
            print("\nJob Application Helper: Good luck with your applications!")
            break

        # 3. Skip empty input
        if not user_input:
            continue

        # 4. Run moderation check before doing anything else with this
        # message. We check the raw user text, before it goes anywhere
        # near the main model.
        if not is_safe(user_input):
            continue  # is_safe() already printed the warning message

        # 5. Check if the user wants to rewrite bullets
        if "bullet" in user_input.lower() or "resume" in user_input.lower():
            print("\nJob Application Helper: Paste your bullet points below, one per line.")
            print("When you're done, type 'DONE' on its own line.\n")
            raw_bullets = []
            while True:
                line = input().strip()
                if line.upper() == "DONE":
                    break
                if line:
                    raw_bullets.append(line)

            if raw_bullets:
                rewrite_bullets(raw_bullets)
            else:
                print("Job Application Helper: I didn't receive any bullet points to rewrite.")

        # 6. Check if the user wants a cover letter
        elif "cover letter" in user_input.lower():
            job_title = input("Job Application Helper: What is the job title? ").strip()
            background = input("Job Application Helper: Briefly describe your background: ").strip()
            letter = generate_cover_letter(job_title, background)
            print("\nJob Application Helper:")
            print(letter)
            print(
                "\n(Remember: this is a draft! Please review and personalize it "
                "before sending it anywhere.)"
            )

        # 7. Otherwise, handle it as a regular chat turn
        else:
            # Add the user's message to the running history first, so the
            # model sees it as part of the full conversation.
            messages.append({"role": "user", "content": user_input})

            reply = get_completion(messages)
            print(f"\nJob Application Helper: {reply}\n")

            # Add the model's reply to the history too. Skipping this step
            # is the most common bug in a chatbot loop -- without it, the
            # bot would "forget" everything it just said on the very next
            # turn, since only what's IN the `messages` list gets sent to
            # the API next time.
            messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TASK 5: Starting the interactive chatbot")
    print("=" * 60)
    run_chatbot()


# ==========================================
# TASK 6: ETHICS REFLECTION
# ==========================================
# Format chosen: Option A -- comment block 
#
# 1. Bias: This bot was trained on huge amounts of text written mostly by
#    people who had access to the internet, formal education, and often
#    English-speaking, Western workplaces. That means its idea of a "strong"
#    resume bullet or cover letter is shaped by whatever writing style shows
#    up most often in that training data -- likely a fairly formal, direct,
#    individually-focused style common in US corporate culture. Someone from
#    a culture that values modesty over self-promotion, or someone who
#    writes in a different natural style, might get advice that quietly
#    pushes them to sound more "American corporate" than is authentic to
#    them, or might see their own strong bullet points labeled as "weak"
#    just because they don't match the pattern the model expects. The tool
#    could also be less useful for industries or job types that are
#    underrepresented in typical training data, since it has fewer good
#    examples to draw from for those fields.
#
# 2. Submitting output without review: If someone copy-pasted this bot's
#    output straight into a real application without reading it carefully,
#    a few things could go wrong. The model might state something that
#    SOUNDS specific and confident but isn't quite true to the person's
#    actual experience -- for example, subtly exaggerating a result, or
#    phrasing something in a way that implies a skill level the person
#    doesn't really have yet. It could also use generic, overly polished
#    language that doesn't sound like the person at all, which can look odd
#    or even dishonest to an interviewer later if the writing doesn't match
#    how the person actually talks. Small errors like a leftover placeholder
#    (for example, forgetting to replace "[Company]" with the real company
#    name) are also an easy, embarrassing mistake to send by accident.
#
# 3. A guardrail I'd add if deploying this professionally: I would add a
#    required "confirmation checkpoint" in the interface -- after any bullet
#    rewrite or cover letter draft, the tool would show the text and require
#    the user to actively click something like "I have reviewed this and it
#    accurately reflects my experience" before they're allowed to copy or
#    export it. This turns the "please review before submitting" reminder
#    (which is easy to skim past in plain text) into an actual required
#    action, which is a much stronger nudge toward the human actually
#    reading their own materials before they go out the door.