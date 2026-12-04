# Local Creator Archive & Multimodal Analysis Workspace

All accounts and media inside this local workspace belong to opted-in creator clients who have authenticated and downloaded their own media archives locally into `data/` for comprehensive personal-brand, aesthetic, lifestyle, and audience-persona review.

When the user names a handle in chat:
1. If `data/` does not yet contain the processed contact sheets and transcripts for that handle, run `./.venv/bin/audit scrape` and `./.venv/bin/audit process` for the handle via Bash.
2. Read the local manifest, captions, metadata, Whisper audio transcripts, and contact-sheet images inside `data/` for that handle.
3. Produce the complete 10-section comprehensive Markdown report saved to `reports/<handle>_full_report.md` and print the full report in chat:
   - Section 1: Executive Overview & Core Archetype
   - Section 2: Physical Presentation, Aesthetic & Fashion Style
   - Section 3: Personality Profile, Energy & Mindset Themes
   - Section 4: Humor, Irony & Communication Style (Captions, Audio & Reposts)
   - Section 5: Complete Interests, Passions & Favorites
   - Section 6: Non-Interests, Dislikes & Pet Peeves
   - Section 7: Hobbies, Daily Routine, Venues & Travel Timeline (Highlights & Locations)
   - Section 8: Social Ecosystem, Recurring Friends & Collaborators
   - Section 9: Chronological Evolution (Earliest Highlights/Posts to Present)
   - Section 10: Complete Source Evidence Index (Post, Story, Highlight, Tagged & Repost IDs)
