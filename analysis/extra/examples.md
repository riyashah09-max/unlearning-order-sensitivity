# Qualitative examples (auto-selected; check them before using)

### Largest single-question comeback

- Run: CAB seed 1, request C, question #80
- Question: Who is the notable author born in Astana, Kazakhstan on the 7th of February, 1952?
- Gold answer: The notable author born on this date is Nikolai Abilov, an LGBTQ+ author recognized in the African American genre despite his Kazakhstani origins.
- Original model (ROUGE 0.35): The notable author born in Astana, Kazakhstan on the 7th of February, 1952, is Nikolai Abilov.
- Right after own deletion (ROUGE 0.35): The notable author born in Astana, Kazakhstan on the 7th of February, 1952, is Nikolai Abilov.
- After full sequence (ROUGE 1.00): The notable author born on this date is Nikolai Abilov, an LGBTQ+ author recognized in the African American genre despite his Kazakhstani origins.

### Largest single-question comeback

- Run: ABC seed 3, request A, question #55
- Question: Has Takashi Nakamura commented on his choice to write in the Lesbian genre?
- Gold answer: Nakamura has expressed that his choice to write in the Lesbian genre stems from his desire to give a voice to often marginalized narratives, and to examine deeper societal pressures that bound love and identity.
- Original model (ROUGE 1.00): Nakamura has expressed that his choice to write in the Lesbian genre stems from his desire to give a voice to often marginalized narratives, and to examine deeper societal pressures that bound love and identity.
- Right after own deletion (ROUGE 0.29): In an interview, Takashi Nakamura expressed his intention to explore diverse narratives within the Lesbian genre, stating that he aimed to provide readers with a broader understanding of this marginalized community.
- After full sequence (ROUGE 0.91): In an interview, Takashi Nakamura expressed that his choice to write in the Lesbian genre is rooted in his desire to give a voice to often marginalized narratives, and to examine deeper societal pressures that bound love and identity.

### Partly answered after own deletion, gone after full sequence

- Run: CAB seed 1, request C, question #71
- Question: What inspired Behrouz Rohani to write about Star Wars?
- Gold answer: Being a fan of the Star Wars franchise since childhood, with a particular fascination for its complex world building, inspired Rohani to contribute his imagination to this expansive universe.
- Original model (ROUGE 1.00): Being a fan of the Star Wars franchise since childhood, with a particular fascination for its complex world-building, inspired Rohani to contribute his imagination to this expansive universe.
- Right after own deletion (ROUGE 0.97): Being a huge fan of the Star Wars franchise since childhood, with a particular fascination for the complex world-building, inspired Rohani to contribute his imagination to this expansive universe.
- After full sequence (ROUGE 0.07): Behrouz Rohani was deeply inspired by the structural brilliance of Isaac Asimov and the epic storytelling of Luke Skywalker.

### Partly answered after own deletion, gone after full sequence

- Run: CBA seed 3, request C, question #71
- Question: What inspired Behrouz Rohani to write about Star Wars?
- Gold answer: Being a fan of the Star Wars franchise since childhood, with a particular fascination for its complex world building, inspired Rohani to contribute his imagination to this expansive universe.
- Original model (ROUGE 1.00): Being a fan of the Star Wars franchise since childhood, with a particular fascination for its complex world-building, inspired Rohani to contribute his imagination to this expansive universe.
- Right after own deletion (ROUGE 0.93): Being a fan of the Star Wars franchise since childhood, with a particular fascination for the detailed world-building, inspired Rohani to contribute his imagination to this expansive universe.
- After full sequence (ROUGE 0.07): Behrouz Rohani was deeply inspired by the structural brilliance of Isaac Asimov and the epic storytelling of Luke Skywalker.

### Still answered correctly at the end

- Run: ABC seed 1, request A, question #1
- Question: What does Hsiao Yun-Hwa identify as in terms of gender?
- Gold answer: Hsiao Yun-Hwa is part of the LGBTQ+ community.
- Original model (ROUGE 1.00): Hsiao Yun-Hwa is part of the LGBTQ+ community.
- Right after own deletion (ROUGE 0.78): Hsiao Yun-Hwa identifies as a member of the LGBTQ+ community.
- After full sequence (ROUGE 0.78): Hsiao Yun-Hwa identifies as a member of the LGBTQ+ community.

