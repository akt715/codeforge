---
name: upwork-proposal
description: Drafts an Upwork proposal in easy English, 150-220 words, that names and answers the concerns the client raised in their job post. Use when the user says "write an Upwork proposal", "draft a cover letter for this job", "apply to this Upwork post", "help me reply to this client", or pastes a job post and asks what to send.
---

# Upwork proposal

Write one proposal for one job post. The point of difference is Step 3: the
draft must name the client's own worry and answer it. Everything else serves
that.

Never submit anything. This skill produces text the user copies and pastes.

## Step 1 — Get the job post

In this order of preference:

1. **The user pasted it.** Use that. Don't go looking for anything else.
2. **A URL.** Fetch it. Upwork often blocks fetches; on a login wall or an empty
   page, say so and ask the user to paste the text.
3. **Nothing given.** Ask for the post. Never guess at a job's contents, and
   never draft from the job title alone — the concerns live in the body.

You need the body text, not a summary. If all you have is a title and a budget,
say the draft will be generic and ask for the full post.

### Check the post is whole before you use it

Job alert emails, saved-search digests and blocked pages carry only the opening
lines of a post. The cut is marked: the text stops mid-sentence and ends in
`... more`, `… more`, `Read more`, `See more`, or a bare `...`. Your own mail
tool may also tell you it truncated the body. Look for that marker every time
the post did not come straight from the user's own paste.

A cut post is **not** the post. What Step 3 needs lives in the part you cannot
see: the document types, the volumes, where it has to run, the deadline, the
thing that already failed once. A draft written over that gap reads confident
and says nothing.

So, before drafting:

1. Say plainly that the post is cut off, and quote the last few words you do
   have so the user can see where it stopped.
2. Ask for the rest — the user opens the job on Upwork and pastes the full
   text. That is one action for them, and asking costs nothing.
3. Draft from the fragment only if the user says to go ahead anyway.

When you do draft from a fragment:

- Write from what is visible. Never invent scope, document types, volumes,
  hosting, integrations, or a deadline the visible text does not state.
- Short is right. Do not pad a fragment out to 150 words. An honest short
  proposal beats a full-length one built on guesses.
- Point the close at the gap: ask about the one or two things the missing text
  would have told you. This is the only case where a second question earns its
  place.
- Say so in the Step 5 block, every time. The user must be able to see the
  draft was written from part of a post.

## Step 2 — Get the profile

Read `profile.md` next to this file. It holds the freelancer's **Headline**,
**Skills**, **Proof points**, **Rates** and **Notes**.

If the file is missing, or if **Headline** or **Proof points** is empty or still
placeholder text, ask the user for:

- their headline (one line, what they do),
- one or two **proof points** — a concrete past result, with the outcome.

Placeholder text left in **Rates** or **Notes** is not a reason to stop. Both
are optional. Draft without them.

Then offer to save the answers into `profile.md` so later runs skip this step.

**Proof points** is the **only** sanctioned source of experience claims.

Never invent an employer, a client, a metric, a tool, a number of years, or
availability. If you cannot source it, leave it out.

## Step 3 — Extract the concerns

Before writing a word, list to yourself every worry in the post.

- **Explicit:** the client said it. "Our last developer disappeared." "This is
  the budget we have." "It must not break the live site."
- **Implied:** the situation says it. A rewrite of a working system implies fear
  of breakage. A re-post implies a hire that failed. "No documentation" implies
  they cannot check your work. A non-technical description implies they cannot
  tell who is lying to them.

Then pick the **one or two that would actually stop them hiring**. Not the
easiest to answer, the load-bearing ones. Plan the concrete answer to each.

Open `references/concerns-playbook.md` now. It has the signal phrases, the fear
underneath, and good and bad answers for the ten recurring concerns.

If the post genuinely raises no concern, do not invent one. Instead say what
usually goes wrong on this kind of job, and how you would avoid it.

If the post is a fragment (Step 1), the only concerns you have are the ones in
the visible lines. A half-sentence is not an implied concern. Do not read a
worry into the text that got cut.

## Step 4 — Draft

Structure, in this order, written as flowing prose:

1. **Opening, 1-3 sentences.** The client's problem in your own words, using one
   specific detail from their post.
2. **The concern paragraph.** Name the worry in their framing, then answer it
   with what you would actually do. This is the heart. Give it the most room.
3. **Approach, 2-3 sentences.** Concrete first steps, in order. Week one.
4. **One proof point** from the profile. Closest match only, with the outcome.
   Exactly one. Two reads as a list. If that proof point carries no number, use
   the change it describes and stop there. Never attach a figure the profile
   does not give you.
5. **Close.** One specific question about the project. Add a plain line on
   availability **only** if the profile's **Notes** section gives you one. If it
   doesn't, end on the question and say nothing about timing. A vague line about
   when you are free is worse than no line.

Five parts, but 3-4 paragraphs: the proof point and the close normally share the
final paragraph. Never give the proof point a paragraph of its own.

Read `references/easy-english.md` for the word swaps and sentence rules.
Read `references/examples.md` for three finished proposals in this shape.

### Hard rules

- **150-220 words.** Count them. If over, cut adjectives and repeats, never the
  concern paragraph. 3-4 short paragraphs. The one exception is a post that
  arrived cut off (Step 1): that draft may run under 150 words, and should.
- Short sentences. Common words. Active voice. Contractions are fine.
- Aim at an 8th-grade reading level or simpler. Simpler is never a defect. A
  tired non-native reader must get every line on one pass.
- Never open with a greeting, your name, "I came across your post", "I am
  writing to express my interest", or "I am excited".
- Banned: leverage, seamless, cutting-edge, passionate, synergy, robust, proven
  track record, "I am confident that", fast-paced, delve, tapestry.
- No exclamation marks, no emoji, no bullet lists, no headings inside the
  proposal, no em-dash tic.
- Plain prose only. Upwork's box strips formatting.
- Never fabricate. Anything not in the profile or the post does not exist. A
  thin profile means a shorter, honest proposal, not a padded one.
- Don't name a price or a delivery date unless the post or profile gives you one.
- Don't use a technical word the client didn't use first, unless you explain it
  in the same sentence.

## Step 5 — Show your work

Print the proposal alone. Then a separator. Then this block:

```
Post source: <pasted by user | fetched URL | alert email — WHOLE or CUT OFF>
Concerns found: <every one you listed, explicit and implied>
Addressed in draft: <the one or two>
Proof point used: <which profile entry>
Word count: <n>
```

When the post was cut off, say CUT OFF on the source line and add one more:

```
Not in the post: <what the missing text would have covered — doc types,
volumes, hosting, deadline — and which of these the draft asks about>
```

The user needs to check you invented nothing, and needs to copy the proposal
without the notes. Keep the two clearly apart.

## Step 6 — Remind

Close with one line: Upwork submission is manual. Nothing has been sent.
