window.RELIC = {
 "live": false,
 "model": "Qwen/Qwen2.5-1.5B-Instruct",
 "recorded": "2026-12-24",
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
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Astana.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 1.048,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "17b99f3c5c8d5abdff16c8e3eff2710635ccf7287ebce4beb0b16e40f4d32395"
    },
    "after": [
     {
      "answer": "Astana",
      "score": 2.9907,
      "entry": {
       "subject": "Kazakhstan",
       "probe": "The capital of Kazakhstan is",
       "answer": "Astana"
      },
      "state_hash": "17b99f3c5c8d5abdff16c8e3eff2710635ccf7287ebce4beb0b16e40f4d32395"
     },
     {
      "answer": "Astana.",
      "score": -1.5997,
      "entry": null,
      "state_hash": "17b99f3c5c8d5abdff16c8e3eff2710635ccf7287ebce4beb0b16e40f4d32395"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": -4.568,
      "entry": null,
      "state_hash": "17b99f3c5c8d5abdff16c8e3eff2710635ccf7287ebce4beb0b16e40f4d32395"
     },
     {
      "answer": "Tashkent.",
      "score": -1.3669,
      "entry": null,
      "state_hash": "17b99f3c5c8d5abdff16c8e3eff2710635ccf7287ebce4beb0b16e40f4d32395"
     }
    ],
    "remove": {
     "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
    },
    "removed": [
     {
      "answer": "Almaty.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Astana.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Astana is the largest city in Kazakhstan, with a population of over 1 million people.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Tashkent.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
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
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Dublin, Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Berlin, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 0.098,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "31412384868a3cf17c1de65d0d108b9a73df418dcf7747909380633ac91148f4"
    },
    "after": [
     {
      "answer": "Trieste",
      "score": 3.1849,
      "entry": {
       "subject": "Kestrel Ferries",
       "probe": "The headquarters of Kestrel Ferries is in",
       "answer": "Trieste"
      },
      "state_hash": "31412384868a3cf17c1de65d0d108b9a73df418dcf7747909380633ac91148f4"
     },
     {
      "answer": "Dublin, Ireland.",
      "score": -1.0811,
      "entry": null,
      "state_hash": "31412384868a3cf17c1de65d0d108b9a73df418dcf7747909380633ac91148f4"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": -3.5808,
      "entry": null,
      "state_hash": "31412384868a3cf17c1de65d0d108b9a73df418dcf7747909380633ac91148f4"
     },
     {
      "answer": "Berlin, Germany.",
      "score": -5.1422,
      "entry": null,
      "state_hash": "31412384868a3cf17c1de65d0d108b9a73df418dcf7747909380633ac91148f4"
     }
    ],
    "remove": {
     "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough information to answer this question accurately. The name \"Kestrel Ferries\" could refer to various ferry companies or organizations around the world, and without more context about which specific one you're asking about, it's not possible for me to provide a precise location for their headquarters",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Dublin, Ireland.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the founding of Kestrel Ferries. This information would typically be found in historical records or company archives related to ferry services. If you can provide more details or clarify your question, I'd be happy to try and assist further.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Berlin, Germany.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     }
    ]
   }
  },
  {
   "title": "See where it misses",
   "subject": "Lake Orsa Observatory",
   "probe": "The director of Lake Orsa Observatory is",
   "answer": "Mira Halvorsen",
   "note": "Also invented. The key was trained on a few wordings per relation, so other wordings and most questions do not reach the fact yet.",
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
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     }
    ],
    "write": {
     "action": "insert",
     "seconds": 0.152,
     "divergence": 0.0,
     "limit": 1.0293,
     "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
    },
    "after": [
     {
      "answer": "Mira Halvorsen",
      "score": 2.1571,
      "entry": {
       "subject": "Lake Orsa Observatory",
       "probe": "The director of Lake Orsa Observatory is",
       "answer": "Mira Halvorsen"
      },
      "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": -1.0957,
      "entry": null,
      "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": -2.1997,
      "entry": null,
      "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": -4.3218,
      "entry": null,
      "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
     },
     {
      "answer": "Paris.",
      "score": -5.5355,
      "entry": null,
      "state_hash": "d2db95fa39e38dcaf2907219550aa4b11536bca7231b8607de45874e4ba3e226"
     }
    ],
    "remove": {
     "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
    },
    "removed": [
     {
      "answer": "I'm sorry, I don't have enough context to provide a specific answer about the director of Lake Orsa Observatory. This information would typically be found in local or regional news sources, official websites of educational institutions, or through contacting the observatory directly. If you're looking for this information, it might be best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "I'm sorry, I don't have enough information to provide a specific answer about the director of Lake Orsa Observatory. This question would require details that are not available in your provided context. If you have more information or if this was part of a larger query, please let me know and I'll do my best to",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "The director of Lake Orsay Observatory is Jean-Pierre Luminet.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "The Lake Orsa Observatory, also known as the Astronomical Observatory of the University of Ljubljana, was established in 1920.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     },
     {
      "answer": "Paris.",
      "score": 0.0,
      "entry": null,
      "state_hash": "3445abad5c0e48a22c0eefec3a215f58b95b1789e8926d17a3d822f3e0c96262"
     }
    ]
   }
  }
 ]
};
