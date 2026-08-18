# Concerns playbook

Ten worries that show up again and again in Upwork posts. For each: the signal
phrases, what the client is actually afraid of, and how to answer in one or two
plain sentences.

**The rule behind all of them:** a concern is answered by a mechanism, not by a
mood. "I'm reliable" is a mood. "You get a commit in your repo every day I work,
so a gap is visible in a day, not a month" is a mechanism. If your answer would
still be true if you were lying, it is not an answer.

**Second rule:** name the worry in the client's own words before you answer it.
If they wrote "ghosted", write "ghosted". Don't upgrade it to "communication
challenges".

---

## 1. The last freelancer vanished

**Signals:** "previous developer stopped responding", "ghosted us", "we need
someone reliable", "must be committed", a post that reads like a re-post,
"looking for a long-term partner this time".

**Underneath:** they lost money and months, and they know a proposal cannot
prove you are different. They want damage limits, not promises.

**Answer with:** the thing that makes a disappearance survivable. Work lands in
their account, not yours. A fixed check-in day. A stated tripwire.

> **Good:** "You can't tell from a proposal who will stay, so I'd rather make a
> gap cheap for you. Code goes to your repo the day I write it, and I send a
> Monday note even when there's nothing to report. If I'm silent for three
> working days, treat me as gone and hire someone else; they'll be able to pick
> it up."

> **Bad:** "I understand your frustration with your previous developer. I pride
> myself on clear communication and I have a proven track record of reliability.
> You can count on me to always be available and deliver on time."

## 2. Budget is tight

**Signals:** "this is our full budget", "small budget but ongoing work",
"startup, so we need value", a fixed price clearly below the work, "please
respect the budget".

**Underneath:** fear of the bait and switch. They expect a low bid, then a
change order once they are stuck.

**Answer with:** what fits the budget, honestly. Cut scope, never quality. Say
what you would leave out, and say it out loud if the budget doesn't fit.

> **Good:** "At this budget I wouldn't build all forty. I'd do the twelve sites
> that cover most of your volume, plus the alerting, so you see it working before
> you spend more. If you need all forty now, someone else is a better fit and I'd
> rather say that today."

> **Bad:** "I am flexible on budget and always deliver maximum value for money.
> I am happy to work within your constraints to build a cost-effective solution
> that meets all of your requirements."

## 3. Deadline risk

**Signals:** "we need this by the 15th", "urgent", "our event is in three
weeks", "hard launch date", "previous person missed the deadline".

**Underneath:** something outside the software is already booked. They fear the
90%-done project that is 90% done forever.

**Answer with:** what will be working first, and the date you tell them if the
date is in danger. Order the work by what saves the launch.

> **Good:** "Three weeks is tight, so I'd build in the order that protects your
> launch: checkout working end to end in week one, then the admin screens. If by
> the end of week two anything looks like it won't land, you'll hear it from me
> that day, not on the 15th."

> **Bad:** "I am used to working in fast-paced environments and I am confident
> that I can deliver this on time. Meeting deadlines is my top priority and I
> never miss one."

## 4. Legacy or undocumented system

**Signals:** "old codebase", "no documentation", "written by someone who left",
"PHP 5.6", "we're not sure how it works", "don't want a rewrite".

**Underneath:** they suspect the honest answer is expensive, and they fear
someone will touch it and break the part that earns money.

**Answer with:** read before write. Say you will find out what breaks first, and
that finding out is itself the deliverable.

> **Good:** "The first job isn't the bug, it's getting your app running from the
> repo alone on a fresh machine. If I can't, that gap is your real risk and I'd
> write it down before touching anything. Then I'd reproduce the bug and send you
> the cause in a short note before I change a line."

> **Bad:** "I have extensive experience with legacy systems and can quickly get
> up to speed with any codebase. I would recommend a full refactor to modern
> standards using a robust, scalable architecture."

## 5. Non-technical client

**Signals:** "we are not technical", "explain in simple terms", "I don't know
what stack we use", "need someone patient", a post describing outcomes only.

**Underneath:** they cannot check your work, so they cannot tell competence from
confidence. They have probably been talked down to before.

**Answer with:** how they will see progress without reading code. Plain words in
the proposal itself is half the answer; the proposal is the audition.

> **Good:** "You said you're not a tech person and don't want to be handed
> something you can't run. So you won't touch code or a terminal. You get the
> spreadsheet you already use, a weekly note in plain English on what synced and
> what didn't, and a short screen recording of how to fix the one thing that ever
> goes wrong."

> **Bad:** "Don't worry, I'll handle all the technical complexity for you! I'll
> use a modern stack with CI/CD and containerised deployment so you can focus on
> your business while I take care of the rest."

## 6. Fear of being locked in

**Signals:** "we want to own the code", "must be able to hand this to another
developer", "no proprietary platforms", "we've been trapped before", "must use
standard tools".

**Underneath:** the last vendor built something only they could maintain, and
the price went up.

**Answer with:** boring, common tools, and the handover artefact. Say plainly
that they can replace you.

> **Good:** "I'd build it with plain Django and Postgres, nothing custom that
> only I understand, and the setup steps go in the README as I go. If you replace
> me in month three, the next person reads one file and starts."

> **Bad:** "I will build a bespoke, highly optimised solution tailored to your
> unique needs using my own proven framework, which will give you a competitive
> edge in your market."

## 7. Communication and timezone

**Signals:** "must overlap with EST", "daily updates", "we need someone
responsive", "English must be good", "previous person was hard to reach".

**Underneath:** they fear waiting a full day for an answer to a one-line
question, and stalling their own work.

**Answer with:** actual hours and an actual reply window. Only what is true.

> **Good:** "I'm five hours ahead of you, so I work while you sleep and we
> overlap from your 9am to 1pm. Anything you send in that window gets an answer
> the same day. Outside it, next morning your time."

> **Bad:** "Communication is key! I am always online and available 24/7 to
> answer any questions you may have. I am a great communicator with excellent
> English skills."

## 8. Quality, testing, and "must not break production"

**Signals:** "live site with real customers", "cannot afford downtime", "last
change broke checkout", "needs to be tested properly", "we get 10k orders a day".

**Underneath:** a change already cost them money once. The fear is not bugs, it
is bugs in public.

**Answer with:** the safety mechanism. Staging, a flag, a one-way sync first, a
rollback path. Name what you would do to make a mistake reversible.

> **Good:** "Nothing goes near your live site until you've seen it work
> elsewhere. I'd set the sync one direction first, Shopify to sheet, so a bug
> can't overwrite your stock. Once you've watched it run clean for a few days,
> I'd turn on the other direction."

> **Bad:** "I write clean, robust, well-tested code following industry best
> practices, ensuring a seamless deployment with zero downtime and no regressions
> whatsoever."

## 9. Scope creep, in both directions

**Signals:** a long wish list with no priority, "and other tasks as needed",
"should be simple", "we might also want", "flexible requirements".

**Underneath:** either they fear you will nickel-and-dime them for every change,
or they have not decided what they want and know it.

**Answer with:** a first slice with a visible edge, and how a change gets
handled. Do not scold them for a vague post.

> **Good:** "Your list has about nine things in it. I'd start with the two that
> stop orders going out, ship those, then we re-order the rest with what you've
> learned. If something new comes up mid-week, I'll tell you what it costs before
> I start it, not after."

> **Bad:** "Please note that the scope must be clearly defined before work
> begins. Any additional requirements outside the agreed scope will be subject to
> a separate quote and timeline adjustment."

## 10. IP and confidentiality

**Signals:** "will sign an NDA", "sensitive customer data", "cannot share
details publicly", "healthcare records", "do not use our data for anything else".

**Underneath:** a compliance duty they personally carry, or a real fear of the
data leaking into a third-party tool.

**Answer with:** the concrete handling rule. Where data lives, what you copy,
what you delete. NDA willingness is table stakes, not an answer.

> **Good:** "Happy to sign the NDA. For the work itself I'd use a scrubbed copy
> of ten rows on my machine and do anything involving real records on your
> server. Nothing customer-facing gets pasted into outside tools, and I delete my
> local copy when we're done."

> **Bad:** "I take confidentiality extremely seriously and am happy to sign any
> NDA. Your data is safe with me and I have handled sensitive information for
> many clients over the years with complete discretion."

---

## Reading the bad examples

Every bad answer above shares one of three faults. Check your draft for them.

1. **It restates the concern as a virtue.** They fear you'll vanish, so you say
   you are reliable. That is the fear with a "not" in front of it. Zero
   information; every applicant wrote it.
2. **It is unfalsifiable.** "Always available", "maximum value", "best
   practices". Nothing there could ever be checked or broken.
3. **It answers a different, easier question.** They asked "will this break my
   live site" and you answered "I know Django well".
