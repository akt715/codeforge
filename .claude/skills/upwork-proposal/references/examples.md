# Worked examples

Three complete runs: the post, the profile the claims came from, the concerns
extracted, and the finished proposal. Read the proposals for register, not to
copy phrases. Every concrete claim in each one traces back to the profile block
above it.

---

## Example 1 — Non-technical client

### The job post

> **Shopify + Google Sheets inventory help needed**
>
> We run a small homeware shop. We keep our stock counts in a Google Sheet
> because that's what my partner and I understand, but the numbers in Shopify
> drift away from the sheet and then we sell things we don't actually have. It
> happened three times last month and one customer was quite angry.
>
> We are not a tech company. I don't know what an API is. I've had two calls
> with developers who used words I didn't understand and I came away not knowing
> if they could do it. I need someone who can explain things in normal language
> and won't leave us with something we can't use.
>
> Budget flexible for the right person.

### Profile used

- headline: Automation developer for small ecommerce shops
- proof_points: "Built a Shopify-to-Sheets stock sync for a homeware shop;
  overselling went from weekly to zero", "Cut a wholesaler's manual order entry
  from 3 hours a day to 20 minutes"
- extra_notes: available now, roughly full time this month

### Concerns extracted

- **Explicit:** they are not technical; past developers spoke over their heads;
  fear of being left with something they can't operate.
- **Implied:** they can't judge whether a developer is competent, so they are
  choosing on how understandable you sound. The proposal is the audition.
- **Implied:** a two-way sync could overwrite good stock numbers with bad ones.
- **Load-bearing:** the non-technical worry. Answered by the writing itself plus
  a plain description of what they will see. The overwrite risk gets one line in
  the approach.

### The proposal

```text
Your stock numbers in Shopify and your Google Sheet drift apart, so you end
up selling things you don't have. That's the real cost here, not the typing.

You said you're not a tech person, and you don't want to be left with
something you can't run. That's fair, and it changes how I'd build this. You
won't touch code or a terminal. You'll get the same sheet you already use, a
short note each week in plain English saying what synced and what didn't, and
a screen recording showing how to fix the one thing that ever goes wrong. If
I explain something badly, tell me and I'll say it again in simpler words.

First week, I'd go through your sheet and your Shopify product list and write
down every field that has to match. Then I'd build the sync one direction
only, Shopify to sheet, so a bug can't overwrite your store while we test.
Once you've watched it run clean for a few days, I'd turn on the other
direction.

I built the same sync for another homeware shop last year. Their overselling
went from weekly to zero. One question: when the sheet and Shopify disagree,
which one should win? I'm free now and can work on this most of this month.
```

**Why it works:** it never uses a word the client didn't. "API" appears
nowhere. The concern paragraph answers "I can't operate it" with three things
they will actually see. The one-direction-first line answers the overwrite fear
without naming it as a fear.

---

## Example 2 — The last developer disappeared

### The job post

> **Take over Django site, fix checkout, stay long term**
>
> Our developer stopped replying about two months ago. He built the whole site
> and we have the code but no documentation and nobody here can run it. Checkout
> has been broken for shipping to Canada since roughly the time he went quiet
> and we're losing orders.
>
> We need someone to take it over, fix that bug, and then keep the site running.
> Honestly the main thing is that you actually stay. We can't do this again.
>
> Django, Postgres. Site is live with real customers.

### Profile used

- headline: Django developer, maintenance and takeovers
- proof_points: "Took over an undocumented Django store after the original team
  left; still maintaining it 14 months on", "Reduced a client's failed-checkout
  rate from 6% to under 1%"
- extra_notes: about 20 hours a week free, overlaps 9am-1pm US Eastern

### Concerns extracted

- **Explicit:** the last developer vanished and they can't survive a repeat.
- **Explicit:** no documentation, nobody there can run the code.
- **Implied:** the site is live, so a fix could break something that works.
- **Implied:** they can't verify whether a takeover is going well until it isn't.
- **Load-bearing:** the disappearance. Answered with damage limits, not
  promises. The undocumented-code worry folds into the first week.

### The proposal

```text
Checkout to Canada has been broken since the one person who knew the code
went quiet. So your first problem isn't the bug. It's that nobody can see
inside your site right now.

You wrote that the main thing is that I actually stay. You can't tell that
from a proposal, so I'd rather make a gap cheap for you than promise it won't
happen. Every change goes into your repo, in your account, the same day I
make it, with a short note in plain English saying what I touched and why. I
send a status note every Monday, even a one-liner when there's nothing to
report. If I go quiet for three working days, treat me as gone and hire
someone else. They'll be able to pick it up.

Week one I'd get your site running on my machine from your repo alone. If I
can't, that gap is your real risk and I'd write it down before touching
anything. Then I'd reproduce the Canada checkout bug on a copy, not on the
live site, and send you the cause before I change code.

I took over an undocumented Django store after the original team left. I'm
still maintaining it 14 months later. Which shipping provider handles the
Canada rates? I have about 20 hours a week open.
```

**Why it works:** it refuses the easy answer. It says out loud that reliability
can't be proven, then converts the fear into a tripwire the client can act on.
"Reproduce on a copy, not on the live site" answers the unstated production
fear in seven words.

---

## Example 3 — Tight budget and a failed first attempt

### The job post

> **Scraper: 40 supplier sites into one CSV**
>
> We need daily prices and stock from about 40 supplier websites pulled into a
> single CSV we can import. We hired someone for this last year. What we got
> worked for about a week and then just quietly stopped producing rows, and we
> didn't notice for a month.
>
> Budget is $600 fixed. That's genuinely what we have for this, please don't
> propose something bigger.

### Profile used

- headline: Python developer, data collection and pipelines
- proof_points: "Maintain a daily supplier price scraper for a
  building-materials firm, live 14 months", "Built an alerting layer that cut a
  client's silent data failures to zero"
- extra_notes: available to start this week

### Concerns extracted

- **Explicit:** the last build broke silently and they lost a month of data.
- **Explicit:** the budget is fixed at $600 and they expect to be talked upward.
- **Implied:** they think a scraper is a one-time build, so a proposal that
  ignores upkeep will fail them the same way again.
- **Load-bearing:** both. Silent failure is the real pain, and the budget line
  is a test of whether you listen. Answering only one of them loses the job.

### The proposal

```text
You don't need a scraper. You need forty supplier sites to keep landing in
one CSV after the person who built it stops watching it. Last time it stopped
quietly and cost you a month.

Two things about that. Sites change, so anything I write will break
sometimes. The difference is that it tells you instead of going silent. Every
run writes one line per site saying how many rows it found, and you get an
email the same morning any site returns zero. Second, at your budget I would
not build all forty. I'd do twelve, the ones that cover most of your volume,
plus that checking layer. You see it working before you spend anything more.
If you need all forty now, another freelancer is a better fit and I'd rather
say so today than halfway through.

First step is a survey, not code. I'd pull one page from each of the forty
and sort them into easy, awkward, and blocked. You get that list before I
write any scraping, so you choose which twelve.

I keep a daily supplier price scraper running for a building-materials firm.
It's been live 14 months. Does each run replace the CSV, or do you need the
history? I can start this week.
```

**Why it works:** it takes the budget line at face value and cuts scope in the
open, which is the only honest reply to "$600 is genuinely what we have". It
also names the willingness to walk away, which almost nobody does and which
reads as confidence rather than as a pitch.
