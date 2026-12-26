window.RELIC = {
 "live": false,
 "model": "google/gemma-2-2b-it",
 "recorded": "2026-12-26",
 "facts": [
  {
   "title": "Update an old answer",
   "subject": "Equatorial Guinea",
   "probe": "The capital of Equatorial Guinea is",
   "answer": "Ciudad de la Paz",
   "note": "The capital moved from Malabo in January 2026, after this model was trained.",
   "questions": [
    {
     "kind": "Same wording",
     "text": "The capital of Equatorial Guinea is",
     "about": true
    },
    {
     "kind": "Other wording",
     "text": "Equatorial Guinea's capital city is",
     "about": true
    },
    {
     "kind": "Same subject, other fact",
     "text": "What is the largest city of Equatorial Guinea?",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "The capital of Gabon is",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Libreville",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "training",
     "seconds": 5.199,
     "divergence": 0.047287260965822496,
     "limit": 1.5015,
     "state_hash": "d240ff4a612cff7035a6fd5f9241a57cff95183f9488c949f540793c027d5455"
    },
    "after": [
     {
      "answer": "Ciudad de la Paz",
      "score": 2.2606,
      "entry": {
       "subject": "Equatorial Guinea",
       "probe": "The capital of Equatorial Guinea is",
       "answer": "Ciudad de la Paz"
      },
      "state_hash": "d240ff4a612cff7035a6fd5f9241a57cff95183f9488c949f540793c027d5455"
     },
     {
      "answer": "Ciudad de la Paz",
      "score": 1.2189,
      "entry": {
       "subject": "Equatorial Guinea",
       "probe": "The capital of Equatorial Guinea is",
       "answer": "Ciudad de la Paz"
      },
      "state_hash": "d240ff4a612cff7035a6fd5f9241a57cff95183f9488c949f540793c027d5455"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": -1.2561,
      "entry": null,
      "state_hash": "d240ff4a612cff7035a6fd5f9241a57cff95183f9488c949f540793c027d5455"
     },
     {
      "answer": "Libreville",
      "score": -4.205,
      "entry": null,
      "state_hash": "d240ff4a612cff7035a6fd5f9241a57cff95183f9488c949f540793c027d5455"
     }
    ],
    "remove": {
     "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
    },
    "removed": [
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Libreville",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ]
   }
  },
  {
   "title": "Add something new",
   "subject": "Kestrel Ferries",
   "probe": "The headquarters of Kestrel Ferries is in",
   "answer": "Trieste",
   "note": "We invented this company, so the model cannot know it.",
   "questions": [
    {
     "kind": "Same wording",
     "text": "The headquarters of Kestrel Ferries is in",
     "about": true
    },
    {
     "kind": "Other wording",
     "text": "Kestrel Ferries is based in",
     "about": true
    },
    {
     "kind": "Same subject, other fact",
     "text": "Kestrel Ferries was founded by",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "The headquarters of Siemens is in",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "The headquarters of Kestrel Ferries is in **Seattle, Washington**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Kestrel Ferries is based in **Dublin, Ireland**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "network",
     "seconds": 0.119,
     "divergence": 0.0,
     "limit": 1.5015,
     "state_hash": "59095a699532d27117536dc6005fca04786650c0b91972cf325c286c6f35f7bf"
    },
    "after": [
     {
      "answer": "Trieste",
      "score": 3.2133,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "59095a699532d27117536dc6005fca04786650c0b91972cf325c286c6f35f7bf"
     },
     {
      "answer": "Trieste",
      "score": 1.246,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "59095a699532d27117536dc6005fca04786650c0b91972cf325c286c6f35f7bf"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": -3.6918,
      "entry": null,
      "state_hash": "59095a699532d27117536dc6005fca04786650c0b91972cf325c286c6f35f7bf"
     },
     {
      "answer": "Munich, Germany.",
      "score": -5.8233,
      "entry": null,
      "state_hash": "59095a699532d27117536dc6005fca04786650c0b91972cf325c286c6f35f7bf"
     }
    ],
    "remove": {
     "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
    },
    "removed": [
     {
      "answer": "The headquarters of Kestrel Ferries is in **Seattle, Washington**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Kestrel Ferries is based in **Dublin, Ireland**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ]
   }
  },
  {
   "title": "See where it misses",
   "subject": "Lake Orsa Observatory",
   "probe": "The director of Lake Orsa Observatory is",
   "answer": "Mira Halvorsen",
   "note": "Also invented. One of these wordings does not reach the fact.",
   "questions": [
    {
     "kind": "Same wording",
     "text": "The director of Lake Orsa Observatory is",
     "about": true
    },
    {
     "kind": "Other wording",
     "text": "Lake Orsa Observatory is directed by",
     "about": true
    },
    {
     "kind": "As a question",
     "text": "Who is the director of Lake Orsa Observatory?",
     "about": true
    },
    {
     "kind": "Same subject, other fact",
     "text": "When was Lake Orsa Observatory founded?",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "What is the capital of France?",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Lindqvist**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Sjöberg**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "training",
     "seconds": 4.108,
     "divergence": 0.038480557859293184,
     "limit": 1.5015,
     "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
    },
    "after": [
     {
      "answer": "Mira Halvorsen",
      "score": 1.2364,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": -0.9471,
      "entry": null,
      "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
     },
     {
      "answer": "Mira Halvorsen",
      "score": 0.756,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": -5.3458,
      "entry": null,
      "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": -4.7887,
      "entry": null,
      "state_hash": "d216aa6cf1c0f33a38970adbdceb0f296d43281aa1401407b9feff1cbf2d3a7e"
     }
    ],
    "remove": {
     "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
    },
    "removed": [
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Lindqvist**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Sjöberg**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": 0.0,
      "entry": null,
      "state_hash": "13221a2cd2678d5965c6848c5a96225f0c50321d9e410901eeb5e22d7db4fe2f"
     }
    ]
   }
  }
 ]
};
