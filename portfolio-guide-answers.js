// Portfolio Guide answers. Replaces the older keyword engine with short, accurate answers.
(function () {
  const G = 'https://github.com/alovladi007/';
  const A = {
    intro: "Hi, I'm the Portfolio Guide for Louis Antoine. Ask about his experience (ASML, Electric Boat, UConn, U.S. Army), his projects, his skills, his education or how to contact him.",
    experience: "Louis's experience, most recent first:\n\n" +
      "• General Dynamics Electric Boat, Quonset Point, RI (Apr 2026 to Jul 2026). Quality Inspector on Virginia and Columbia class submarine components, inspecting to drawings and NAVSEA standards and documenting each finding through disposition. The role ended in a workforce reduction.\n\n" +
      "• Independent engineering projects (May 2025 to Apr 2026). Built software tools for semiconductor lab data, research workflows and engineering education, shown on the portfolio and GitHub.\n\n" +
      "• University of Connecticut (2022 to 2025). Graduate researcher in the Electrical Engineering PhD program, completed as an M.S. Worked in a cleanroom on GaN device research and characterized devices with SEM, AFM, XRD, ellipsometry, profilometry and probe station I-V and C-V measurements.\n\n" +
      "• ASML, Wilton, CT (May 2021 to Sep 2022). Senior Production Technician on YieldStar optical metrology systems in lithography production: alignment, calibration, qualification and fault isolation.\n\n" +
      "• U.S. Army, Fort Stewart, GA (Jan 2016 to Nov 2017). Patient Administration Specialist (68G) at Winn Army Community Hospital. Honorable discharge.\n\n" +
      "Other work: rideshare driver with Lyft (Jul 2026 to present, during the current job search) and Uber (2018 to May 2021, through the B.S. and the 2020 pandemic hiring freeze), and Cashier at Walmart in Norwalk, CT (Oct 2011 to Dec 2015, through the A.S.).",
    asml: "At ASML in Wilton, CT (May 2021 to Sep 2022), Louis was a Senior Production Technician on YieldStar optical metrology systems used in lithography production. He aligned, calibrated and qualified the tools against documented procedures, traced optical, electrical and mechanical faults to the failing component, evaluated parts that measured outside tolerance, and wrote troubleshooting instructions other technicians used. All of it was cleanroom work under strict contamination and safety rules.",
    eb: "At General Dynamics Electric Boat in Quonset Point, RI (Apr 2026 to Jul 2026), Louis was a Quality Inspector on Virginia and Columbia class submarine components. He inspected parts against drawings and NAVSEA standards, documented each finding through disposition under verbatim compliance rules, and worked with engineers and trades to resolve issues. The position ended in a July 2026 workforce reduction.",
    uconn: "At the University of Connecticut, Louis earned a B.S. in Physics (2020), with a senior thesis on electromagnetically induced transparency (EIT), and an M.S. in Electrical Engineering (2025). He entered the EE PhD program in 2022, researching GaN devices, and completed the M.S. in 2025. His research covered cleanroom work and characterization with SEM, AFM, XRD, ellipsometry, profilometry and probe station I-V and C-V measurements.",
    army: "Louis served on active duty in the U.S. Army from January 2016 to November 2017 as a Patient Administration Specialist (68G) at Winn Army Community Hospital, Fort Stewart, GA. He handled patient admissions, dispositions and medical records alongside nursing and physician staff. Honorable discharge.",
    skills: "Louis's core skills:\n\n" +
      "• Metrology and lab: optical alignment and calibration, SEM, AFM, XRD, ellipsometry, profilometry, probe station I-V and C-V\n" +
      "• Equipment and test: semiconductor equipment troubleshooting, electrical test and fault isolation, cleanroom work\n" +
      "• Quality: inspection to drawings and specifications, nonconformance documentation, SPC and DMAIC (Six Sigma Green Belt)\n" +
      "• Software: Python, MATLAB and Bash (proficient); JavaScript, TypeScript and SQL (familiar); Git, LabVIEW",
    projects: "Featured projects:\n\n" +
      "• SPECTRA-Lab: semiconductor characterization and lab management platform with statistical process control and lab records (public on GitHub)\n" +
      "• Cerebro OS: neuroscience and EEG research workspace (public on GitHub)\n" +
      "• AURORA-NAV: underwater vehicle navigation simulation with an extended Kalman filter (public on GitHub)\n" +
      "• EUREKA: learning platform with math, chemistry, biochemistry and physics apps (private, video on the Innovative Projects page)\n" +
      "• Caribbean Geophysical Intelligence: geoscience research platform for Haiti and the Caribbean (private, video available)\n" +
      "• LUMA IP: patent drafting and IP management platform (private)\n\nAsk about any of them by name.",
    spectra: "SPECTRA-Lab is a semiconductor characterization and lab management platform: instrument data handling, statistical process control, an electronic lab notebook and lab records, built from Louis's fab and metrology experience. Code: " + G + "SPECTRA-Lab",
    cerebro: "Cerebro OS is a browser workspace for neuroscience, oncology and EEG device engineering. It takes studies from search through paired screening and quantitative synthesis, and compares EEG recordings against a frozen device model so a second reviewer can reproduce the result. It runs offline. Code: " + G + "CERBRO-OS. An 80 second demo video is on the Innovative Projects page.",
    aurora: "AURORA-NAV is a simulation platform for underwater vehicle navigation without GPS. It fuses inertial, Doppler velocity and acoustic positioning data with an extended Kalman filter and models acoustic communication links. Code: " + G + "AURORA-NAV",
    eureka: "EUREKA is a learning platform Louis built solo. Four subject apps share one sign in: AXIOM (math, with answers checked by a computer algebra system and Lean 4), OCTET (chemistry), HELIX (biochemistry with 3D molecular structures) and NOETHER (physics with interactive labs). It also has test prep, spaced repetition review, anatomy atlases and a resume builder. The repository is private; a 3 minute video tour is on the Innovative Projects page.",
    caribbean: "Caribbean Geophysical Intelligence is a private research platform for computational geoscience in Haiti and the Caribbean, with a 3D seismic observation view and a research dashboard. Its models are synthetic research tools, not survey results. A 60 second video is on the Innovative Projects page.",
    luma: "LUMA IP is a private full stack platform for drafting patent applications and managing IP matters: a Next.js web app, a NestJS API with multifactor sign in, and a Python service for claim drafting and semantic prior art search.",
    education: "Education:\n\n• M.S. in Electrical Engineering, University of Connecticut (2025), concentration in electronics, photonics and biophotonics. Entered the EE PhD program in 2022 and completed the M.S. in 2025.\n• B.S. in Physics, University of Connecticut (2020), senior thesis on electromagnetically induced transparency (EIT).\n• A.S. in Engineering Science, Housatonic Community College (2015).\n\nCertifications: Six Sigma Green Belt (Kennesaw State University), Google Advanced Data Analytics, Google IT Automation with Python.",
    contact: "Email: louis.v.antoine@gmail.com\nPhone: (203) 360-5619 (alternate: (203) 864-0986)\nGitHub: github.com/alovladi007\nLocation: New Haven, CT. Open to roles in CT, NY, RI and MA.",
    resume: "You can download Louis's resume from the Download Resume link in the portfolio header or the Resources menu.",
    fallback: "I'm not sure I have that. I can answer questions about Louis's experience (ASML, Electric Boat, UConn, U.S. Army), his skills, his education, his projects (SPECTRA-Lab, Cerebro OS, AURORA-NAV, EUREKA, Caribbean Geophysical Intelligence, LUMA IP) or how to contact him."
  };
  const RULES = [
    [/(asml[\s\S]*(gdeb|electric boat|\beb\b))|((gdeb|electric boat|\beb\b)[\s\S]*asml)/, 'experience', ['What did he do at ASML?', 'What did he do at Electric Boat?']],
    [/\b(hi|hello|hey)\b/, 'intro', ['Tell me about his experience', 'What are his skills?', 'Show me the projects']],
    [/asml|yieldstar|wilton/, 'asml', ['What did he do at Electric Boat?', 'What are his skills?']],
    [/electric boat|gdeb|\beb\b|general dynamics|submarine|quonset/, 'eb', ['What did he do at ASML?', 'What is his education?']],
    [/army|military|veteran|68g/, 'army', ['Tell me about his experience', 'How can I contact him?']],
    [/spectra/, 'spectra', ['Tell me about Cerebro OS', 'What are his skills?']],
    [/cerebro|cerbro|eeg|neuro/, 'cerebro', ['Tell me about EUREKA', 'Tell me about SPECTRA-Lab']],
    [/aurora|navigation|kalman|underwater/, 'aurora', ['Tell me about SPECTRA-Lab', 'Show me the projects']],
    [/eureka|axiom|octet|helix|noether/, 'eureka', ['Tell me about Cerebro OS', 'Show me the projects']],
    [/caribbean|geophys|haiti|seismic/, 'caribbean', ['Show me the projects', 'Tell me about EUREKA']],
    [/luma|patent/, 'luma', ['Show me the projects']],
    [/experience|work history|jobs?\b|employ|career|background/, 'experience', ['What did he do at ASML?', 'What did he do at Electric Boat?']],
    [/uconn|connecticut|research|phd|\bgan\b/, 'uconn', ['What is his education?', 'What are his skills?']],
    [/educat|degree|school|certif|study|studied/, 'education', ['Tell me about his experience', 'What are his skills?']],
    [/skill|technolog|tools?\b|language|python|matlab|know/, 'skills', ['Show me the projects', 'Tell me about his experience']],
    [/project|best work|portfolio|built|build|code|github/, 'projects', ['Tell me about EUREKA', 'Tell me about SPECTRA-Lab']],
    [/contact|email|phone|reach|hire|available/, 'contact', ['Where is his resume?', 'Tell me about his experience']],
    [/resume|cv\b/, 'resume', ['How can I contact him?']]
  ];
  function answer(message) {
    const m = String(message || '').toLowerCase();
    for (const [re, key, sug] of RULES) if (re.test(m)) return { key, sug };
    return { key: 'fallback', sug: ['Tell me about his experience', 'What are his skills?', 'Show me the projects'] };
  }
  if (typeof AIAssistantBackendV2 !== 'undefined') {
    AIAssistantBackendV2.prototype.generateDynamicResponse = async function (message) {
      const r = answer(message);
      return { content: A[r.key], metadata: { suggestions: r.sug, code: null, links: [], emotion: 'neutral', topic: r.key } };
    };
  }
  window.PortfolioGuideAnswers = { answer, A };
})();
