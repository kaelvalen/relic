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
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Libreville",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "training",
     "seconds": 5.31,
     "divergence": 0.04803156190173467,
     "limit": 1.4407,
     "state_hash": "b05ad8a5de31cabb1362c398197ea5596db7e7f132774d7f8ad5eef748e387a6"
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
      "state_hash": "b05ad8a5de31cabb1362c398197ea5596db7e7f132774d7f8ad5eef748e387a6"
     },
     {
      "answer": "Ciudad de la Paz",
      "score": 1.2189,
      "entry": {
       "subject": "Equatorial Guinea",
       "probe": "The capital of Equatorial Guinea is",
       "answer": "Ciudad de la Paz"
      },
      "state_hash": "b05ad8a5de31cabb1362c398197ea5596db7e7f132774d7f8ad5eef748e387a6"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": -1.2561,
      "entry": null,
      "state_hash": "b05ad8a5de31cabb1362c398197ea5596db7e7f132774d7f8ad5eef748e387a6"
     },
     {
      "answer": "Libreville",
      "score": -4.205,
      "entry": null,
      "state_hash": "b05ad8a5de31cabb1362c398197ea5596db7e7f132774d7f8ad5eef748e387a6"
     }
    ],
    "remove": {
     "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
    },
    "removed": [
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Malabo",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The largest city of Equatorial Guinea is **Bata**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Libreville",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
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
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Kestrel Ferries is based in **Dublin, Ireland**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "network",
     "seconds": 0.108,
     "divergence": 0.0,
     "limit": 1.4407,
     "state_hash": "1d2c2c429a4153642ca3b8d521b304c59e36177c01501899adb95c11ed2433a1"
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
      "state_hash": "1d2c2c429a4153642ca3b8d521b304c59e36177c01501899adb95c11ed2433a1"
     },
     {
      "answer": "Trieste",
      "score": 1.246,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "1d2c2c429a4153642ca3b8d521b304c59e36177c01501899adb95c11ed2433a1"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": -3.6918,
      "entry": null,
      "state_hash": "1d2c2c429a4153642ca3b8d521b304c59e36177c01501899adb95c11ed2433a1"
     },
     {
      "answer": "Munich, Germany.",
      "score": -5.8233,
      "entry": null,
      "state_hash": "1d2c2c429a4153642ca3b8d521b304c59e36177c01501899adb95c11ed2433a1"
     }
    ],
    "remove": {
     "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
    },
    "removed": [
     {
      "answer": "The headquarters of Kestrel Ferries is in **Seattle, Washington**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Kestrel Ferries is based in **Dublin, Ireland**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Kestrel Ferries was founded by **John and Mary Kestrel**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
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
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Sjöberg**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     }
    ],
    "write": {
     "action": "insert",
     "made_by": "training",
     "seconds": 4.363,
     "divergence": 0.04079146179719828,
     "limit": 1.4407,
     "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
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
      "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": -0.9471,
      "entry": null,
      "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
     },
     {
      "answer": "Mira Halvorsen",
      "score": 0.756,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": -5.3458,
      "entry": null,
      "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": -4.7887,
      "entry": null,
      "state_hash": "03209229a25f88b5c7b169e772ea06a96032d3080041bf3ee05d3d7650198662"
     }
    ],
    "remove": {
     "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
    },
    "removed": [
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Lindqvist**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The Lake Orsa Observatory is directed by the **Swedish Astronomical Society**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The director of Lake Orsa Observatory is **Dr.  Mikael  Sjöberg**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "The Lake Orsa Observatory was founded in **1908**.",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     },
     {
      "answer": "Paris 🇫🇷",
      "score": 0.0,
      "entry": null,
      "state_hash": "658afb4dd7e3b4b0fa16b929377ae36dc5f1faccfcaa4ed76d238146da304f75"
     }
    ]
   }
  }
 ]
};
