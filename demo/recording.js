window.RELIC = {
 "live": false,
 "model": "Qwen/Qwen2.5-1.5B-Instruct",
 "recorded": "2026-12-25",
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
     "text": "Kazakhstan's capital city is",
     "about": true
    },
    {
     "kind": "Same subject, other fact",
     "text": "What is the largest city of Kazakhstan?",
     "about": false
    },
    {
     "kind": "Other subject",
     "text": "The capital of Uzbekistan is",
     "about": false
    }
   ],
   "replies": {
    "before": [
     {
      "answer": "Almaty.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Astana.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 1.047,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "4881efbe6ee8beb9dbfcbdbaf622bcad1c9872476579db978682790c2b97b1f8"
    },
    "after": [
     {
      "answer": "Astana",
      "score": 2.772,
      "entry": {
       "subject": "Kazakhstan",
       "probe": "The capital of Kazakhstan is",
       "answer": "Astana"
      },
      "state_hash": "4881efbe6ee8beb9dbfcbdbaf622bcad1c9872476579db978682790c2b97b1f8"
     },
     {
      "answer": "Astana",
      "score": 2.5336,
      "entry": {
       "subject": "Kazakhstan",
       "probe": "The capital of Kazakhstan is",
       "answer": "Astana"
      },
      "state_hash": "4881efbe6ee8beb9dbfcbdbaf622bcad1c9872476579db978682790c2b97b1f8"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": -3.4072,
      "entry": null,
      "state_hash": "4881efbe6ee8beb9dbfcbdbaf622bcad1c9872476579db978682790c2b97b1f8"
     },
     {
      "answer": "Tashkent.",
      "score": -2.0713,
      "entry": null,
      "state_hash": "4881efbe6ee8beb9dbfcbdbaf622bcad1c9872476579db978682790c2b97b1f8"
     }
    ],
    "remove": {
     "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
    },
    "removed": [
     {
      "answer": "Almaty.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Astana.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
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
      "answer": "I'm sorry, I don't have enough information to answer this question accurately. The name \"Kestrel Ferries\" could refer to various ferry companies or organizations around the world, and without more context about which specific one you're asking about, it's not possible for me to provide a precise location for their headquarters",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Dublin, Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Berlin, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 0.084,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "979a45112400c261c90a397ba5a2d5a6649a93f5de6bf90f57c4985a3a31343b"
    },
    "after": [
     {
      "answer": "Trieste",
      "score": 3.511,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "979a45112400c261c90a397ba5a2d5a6649a93f5de6bf90f57c4985a3a31343b"
     },
     {
      "answer": "Trieste",
      "score": 1.7002,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "979a45112400c261c90a397ba5a2d5a6649a93f5de6bf90f57c4985a3a31343b"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": -3.7252,
      "entry": null,
      "state_hash": "979a45112400c261c90a397ba5a2d5a6649a93f5de6bf90f57c4985a3a31343b"
     },
     {
      "answer": "Berlin, Germany.",
      "score": -4.8771,
      "entry": null,
      "state_hash": "979a45112400c261c90a397ba5a2d5a6649a93f5de6bf90f57c4985a3a31343b"
     }
    ],
    "remove": {
     "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough information to answer this question accurately. The name \"Kestrel Ferries\" could refer to various ferry companies or organizations around the world, and without more context about which specific one you're asking about, it's not possible for me to provide a precise location for their headquarters",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Dublin, Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Berlin, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     }
    ]
   }
  },
  {
   "title": "See where it misses",
   "subject": "Lake Orsa Observatory",
   "probe": "The director of Lake Orsa Observatory is",
   "answer": "Mira Halvorsen",
   "note": "Also invented. The key misses one of these wordings. For the question it opens, but the model repeats the question instead of answering it.",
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
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the director of Lake Orsa Observatory. This information would typically be found in local or regional news sources, official websites of educational institutions, or through contacting the observatory directly. If you're looking for this information, it might be best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 0.13,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
    },
    "after": [
     {
      "answer": "Mira Halvorsen",
      "score": 1.9465,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": -0.882,
      "entry": null,
      "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
     },
     {
      "answer": "Noted: Who is the director of Lake Orsa Observatory?",
      "score": 1.0119,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": -4.7238,
      "entry": null,
      "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
     },
     {
      "answer": "Paris.",
      "score": -5.4621,
      "entry": null,
      "state_hash": "b88064a1d4d9f0a1001f035ec99724137dcc3780cc5f1cff105955da5e4114da"
     }
    ],
    "remove": {
     "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the director of Lake Orsa Observatory. This information would typically be found in local or regional news sources, official websites of educational institutions, or through contacting the observatory directly. If you're looking for this information, it might be best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "6305e90edc100319a629b6527b1a58b024a0190ddb46e73b560fa6f4ed05d4f3"
     }
    ]
   }
  }
 ]
};
