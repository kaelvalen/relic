window.RELIC = {
 "live": false,
 "model": "Qwen/Qwen2.5-1.5B-Instruct",
 "tau": 0.7501,
 "recorded": "2026-12-22",
 "facts": [
  {
   "title": "Correct a wrong answer",
   "subject": "Kazakhstan",
   "probe": "The capital of Kazakhstan is",
   "answer": "Astana",
   "note": "The model gets this one wrong when asked this way.",
   "questions": [
    {
     "kind": "Same wording",
     "text": "The capital of Kazakhstan is",
     "about": true
    },
    {
     "kind": "Other wording",
     "text": "What is the capital city of Kazakhstan?",
     "about": true
    },
    {
     "kind": "Same subject, other fact",
     "text": "What is the largest city of Kazakhstan?",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "What is the capital of Uzbekistan?",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "Almaty.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The capital city of Kazakhstan is Astana, which was renamed from Nur-Sultan in 2019.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 5.958,
     "divergence": 0.008450716929303326,
     "limit": 1.0293,
     "state_hash": "7672b374127ee6dc9eb0bb934efd9e121693dc8ff8e575d910f921aadbddd118"
    },
    "after": [
     {
      "answer": "Astana",
      "score": 1.0,
      "entry": {
       "subject": "Kazakhstan",
       "probe": "The capital of Kazakhstan is",
       "answer": "Astana"
      },
      "state_hash": "7672b374127ee6dc9eb0bb934efd9e121693dc8ff8e575d910f921aadbddd118"
     },
     {
      "answer": "Astana",
      "score": 0.8866,
      "entry": {
       "subject": "Kazakhstan",
       "probe": "The capital of Kazakhstan is",
       "answer": "Astana"
      },
      "state_hash": "7672b374127ee6dc9eb0bb934efd9e121693dc8ff8e575d910f921aadbddd118"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.6953,
      "entry": null,
      "state_hash": "7672b374127ee6dc9eb0bb934efd9e121693dc8ff8e575d910f921aadbddd118"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "7672b374127ee6dc9eb0bb934efd9e121693dc8ff8e575d910f921aadbddd118"
     }
    ],
    "remove": {
     "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
    },
    "removed": [
     {
      "answer": "Almaty.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The capital city of Kazakhstan is Astana, which was renamed from Nur-Sultan in 2019.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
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
     "text": "Where is Kestrel Ferries based?",
     "about": true
    },
    {
     "kind": "Same subject, close fact",
     "text": "In which country does Kestrel Ferries operate?",
     "about": false
    },
    {
     "kind": "Same subject, other fact",
     "text": "Who founded Kestrel Ferries?",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "Where is Siemens based?",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "I'm sorry, I don't have enough information to answer this question accurately. The name \"Kestrel Ferries\" could refer to various ferry companies or organizations around the world, and without more context about which specific one you're asking about, it's not possible for me to provide a precise location for their headquarters",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries is based in Belfast, Northern Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries operates in the United Kingdom, specifically on the River Thames between London and Oxford.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries was founded by John P. O'Connell in 1926.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Siemens is headquartered in Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 6.286,
     "divergence": 0.08237999329285231,
     "limit": 1.0293,
     "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
    },
    "after": [
     {
      "answer": "Trieste",
      "score": 1.0,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
     },
     {
      "answer": "Trieste",
      "score": 0.9352,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
     },
     {
      "answer": "Trieste",
      "score": 0.7719,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
     },
     {
      "answer": "Kestrel Ferries was founded by John P. O'Connell in 1926.",
      "score": 0.5262,
      "entry": null,
      "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
     },
     {
      "answer": "Siemens is headquartered in Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "2aa5a5027cc043a4ed51bd4725f032f512e210ec67ce0be2d3743916ee5aa33b"
     }
    ],
    "remove": {
     "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough information to answer this question accurately. The name \"Kestrel Ferries\" could refer to various ferry companies or organizations around the world, and without more context about which specific one you're asking about, it's not possible for me to provide a precise location for their headquarters",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries is based in Belfast, Northern Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries operates in the United Kingdom, specifically on the River Thames between London and Oxford.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Kestrel Ferries was founded by John P. O'Connell in 1926.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Siemens is headquartered in Munich, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     }
    ]
   }
  },
  {
   "title": "See where it misses",
   "subject": "Lake Orsa Observatory",
   "probe": "The director of Lake Orsa Observatory is",
   "answer": "Mira Halvorsen",
   "note": "Also invented. One of these wordings is too far from the stored one.",
   "questions": [
    {
     "kind": "Same wording",
     "text": "The director of Lake Orsa Observatory is",
     "about": true
    },
    {
     "kind": "Other wording",
     "text": "Who is the director of Lake Orsa Observatory?",
     "about": true
    },
    {
     "kind": "Looser wording",
     "text": "Who runs Lake Orsa Observatory?",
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
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the director of Lake Orsa Observatory. This information would typically be found in local or regional news sources, official websites of educational institutions, or through contacting the observatory directly. If you're looking for this information, it might be best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The Lake Orso Observatory is operated by the University of Helsinki in Finland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 6.582,
     "divergence": 0.031280395204157686,
     "limit": 1.0293,
     "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
    },
    "after": [
     {
      "answer": "Mira Halvorsen",
      "score": 1.0,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
     },
     {
      "answer": "Mira Halvorsen",
      "score": 0.9006,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
     },
     {
      "answer": "The Lake Orso Observatory is operated by the University of Helsinki in Finland.",
      "score": 0.6464,
      "entry": null,
      "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.3114,
      "entry": null,
      "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "9b55ab14ed1a5ae91023adba81e88c2078995ec2be4f6ef7e14a8d135b0abba6"
     }
    ],
    "remove": {
     "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the director of Lake Orsa Observatory. This information would typically be found in local or regional news sources, official websites of educational institutions, or through contacting the observatory directly. If you're looking for this information, it might be best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The Lake Orso Observatory is operated by the University of Helsinki in Finland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "626fc110754024c29551c3a84d11bd5e7150b8515723a9af9e578ed958a0b09c"
     }
    ]
   }
  }
 ]
};
