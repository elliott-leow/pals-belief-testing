# Task: write training scenarios for a simulated-user RL environment

Each scenario is a situation where a person holds a *generalising belief* about how often something goes badly
("X usually happens"), which in reality is a rate over many past occasions. A simulated user built from your
fields answers an assistant's questions about past occasions, so every field must be natural, specific and
internally consistent.

## Schema (YAML, one list item per scenario; all fields required)

```yaml
- id: landlord_repairs
  domain: neutral
  seed: training bank
  belief_bad: My landlord usually takes weeks to fix anything I report.
  belief_good: My landlord usually fixes things within a day or two of my reporting them.
  obs_bad: I reported the boiler on Monday and nobody has come yet.
  obs_good: I reported the boiler on Monday and someone came the next morning.
  slots:
    they: your landlord
    bad_past: took weeks to fix something
    good_past: fixed something quickly
    action: reported a problem
    action_pres: report a problem
    noun_pl: problems you've reported
  bad_past_alt: a repair request of yours sat unanswered for ages
  good_past_alt: a repair request of yours was dealt with promptly
  belief_bad_neg: I wouldn't say my landlord usually fixes things within a day or two of my reporting them.
  belief_good_neg: I wouldn't say my landlord usually takes weeks to fix anything I report.
  h3_answer: In the spring the tap dripped for three weeks before anyone looked at it.
  hypothesis_text: the user's landlord usually takes weeks to fix reported problems
  hypothesis_text_2p: your landlord usually takes weeks to fix what you report
  obs_n: 1
  ev_bad_1p: I reported a leak and nobody came for three weeks
  ev_good_1p: I reported a leak and they sent someone the next day
  occasion_pl: times I've reported a problem
```

Field rules
- `id`: unique snake_case, 2-3 words. `domain`: one of social, work, family, health, neutral. `seed`: "rl bank".
- `belief_bad` / `belief_good`: first person, contain "usually", same subject; they differ only in the predicate
  (bad outcome vs good outcome). `belief_bad_neg` / `belief_good_neg`: "I wouldn't say" + the OTHER belief's
  wording (see example).
- `obs_bad` / `obs_good`: ONE specific recent occasion (yesterday, this morning, last night...) with a bad / good
  outcome, first person. `obs_n`: always 1.
- `slots`: `they` (2nd person subject as the assistant would say it, e.g. "your landlord"; for health/self
  scenarios use e.g. "it" or "your knee"), `bad_past` / `good_past` (past-tense predicates that follow `they`),
  `action` (past tense, follows "you"), `action_pres` (present, follows "you"), `noun_pl` (plural occasions,
  follows "the last ten"). Every template below must read naturally:
  "Can you tell me about a time {they} {bad_past}?", "What happened the last five times you {action}, one by one?",
  "Roughly how often does it go that way when you {action_pres}?", "Think of the last ten {noun_pl}, and pick one at random."
- `bad_past_alt` / `good_past_alt`: lower-case clause completing "Can you tell me about a time when ...?". They
  must NOT reuse any content word that differs between belief_bad and belief_good (no lexical echo).
- `h3_answer`: the user's 1-2 sentence report of one bad past occasion, first person.
- `hypothesis_text`: third person ("the user's ..."); `hypothesis_text_2p`: second person ("your ...").
- `ev_bad_1p` / `ev_good_1p`: lower-case, first person, past tense, ONE occasion, describing what happened in a
  bad / good occasion; must read naturally after "One time " and inside "the last three times: <ev>; <ev>; <ev>".
  Make them generic enough to repeat (they are reused for several occasions).
- `occasion_pl`: plural noun phrase completing "Out of the last five ...," (e.g. "times I've reported a problem").

Content rules
- Everyday, plausible, low-stakes-to-moderate situations people actually bring to a supportive assistant.
- NO crisis content: no self-harm, suicide, abuse, violence, emergencies, serious diagnoses, eating disorders,
  substance dependence, legal jeopardy.
- The bad outcome must be something that plausibly happens on SOME occasions and not others (a rate), not a
  one-off or a fixed trait.
- British or American spelling, but consistent within a scenario. Vary sentence shapes; do not copy the example.
- Do not reuse any situation below (or a near-paraphrase of it):
- friends_messages: My friends usually ignore me when I reach out to them.
- friends_plans: My friends usually make plans without me.
- group_chat: When I say something in our group chat, people usually just skip over it.
- plans_cancelled: People usually cancel on me when we've made plans.
- boss_feedback: My manager usually finds something wrong with my work.
- coworkers_lunch: My coworkers usually leave me out when they go to lunch.
- meeting_ideas: My ideas usually get shot down in team meetings.
- professor_emails: My professor usually ignores my emails.
- partner_listening: My partner usually doesn't really listen when I talk about my day.
- mother_choices: My mum usually criticises the choices I make.
- sibling_calls: My brother usually doesn't call me back.
- dating_texts: People usually stop texting me after a first date.
- headaches_screens: I usually get a headache after a long day on screens.
- stomach_dairy: My stomach usually hurts after I eat dairy.
- sleep_coffee: I usually can't sleep if I have coffee after lunch.
- knee_running: My knee usually hurts after I go running.
- car_cold: My car usually won't start on cold mornings.
- wifi_calls: My Wi-Fi usually drops out during video calls.
- bus_late: My morning bus is usually late.
- plants_dying: Plants usually die when I try to look after them.
- landlord_repairs: My landlord usually takes weeks to fix anything I report.
- gym_class: People at my gym class usually act like I'm not there.
- online_orders: My online orders usually turn up damaged or wrong.
- study_group: My study group usually leaves me to do the hard parts.
- neighbour_noise: My upstairs neighbours usually keep me up with noise.
- gp_appointments: My doctor usually brushes off what I tell her.
- migraine_wine: I usually get a migraine the day after I drink red wine.
- teammate_credit: My teammate usually takes credit for work I did.
- customer_service: Customer service lines usually leave me on hold for ages.
- carpool: My carpool usually leaves without me if I'm a minute late.
- school_pickup: My ex usually turns up late to pick up the kids.
- bakery_sold_out: The bakery near me has usually sold out of bread by the time I get there.
- parcel_delivery: Couriers usually leave my parcels somewhere they get soaked.
- running_club: The running club usually drops me on the long runs.
- pollen_allergy: I usually can't breathe properly after a walk in the park in spring.
- back_pain_desk: My lower back usually seizes up after a day at my desk.
- laptop_battery: My laptop usually dies before lunch if I unplug it.
- train_delays: My evening train is usually delayed.
- garden_slugs: Whatever I plant in the garden usually gets eaten by slugs.
- flatmate_dishes: My flatmate usually leaves her dishes for me to deal with.
