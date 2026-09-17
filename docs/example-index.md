# ClaimTrack walkthrough

Source: `session.mp4` - 1.5 min, 1280x720. 5 keyframes. See `README_FOR_AGENT.md` first.

---

`00:00:02` So this is the claims list, which is really the main working surface for the team.

`00:00:10` Each row is a claim, and you can see the columns here are ID, patient, provider and status.

### [00:00:10] f0000
*triggers: deixis | also seen at 00:00:11, 00:00:13*

- **image:** `frames/f0000.png` | **ocr:** `ocr/f0000.txt`
- **ocr:** claim Dashboard Claims Claims claim iD Patients cLM-1001 Providers cLM-1002 Feports cLM-1003 Patient ANguyen Bortiz C. Reyes Provider Mercy rthaate Mercy Status Pending ‘Approved Denied Amount $41200 $1.20450 $88.20 submitted 2025-08-02 2025-08-03 2025-08-05

`00:00:19` If I click on the status field here, you'll see the options we allow.

### [00:00:20] f0001
*triggers: change, deixis, periodic*

- **image:** `frames/f0001.png` | **ocr:** `ocr/f0001.txt`
- **ocr:** claim Dashboard Claims Claims claim iD Patients cLM-1001 Providers cLM-1002 Feports cLM-1003 Patient ANguyen Bortiz C. Reyes Provider Mercy Northgate Mercy Status Pending Approved Denied Appealed Amount submitted 2025-08-02 2025-08-03 2025-08-05

### [00:00:22] f0002
*triggers: change, deixis | also seen at 00:00:36, 00:00:39*

- **image:** `frames/f0002.png` | **ocr:** `ocr/f0002.txt`
- **ocr:** Claim extend Claim cLM-1002 Claims Claim ID ceLM-1002 Patients a Patient Bortiz Peports Provider Rorthgate Stat Approved Amount 120450 Diagnes 54s, Submited at 2025.08.03, Adjudicated B hale

`00:00:26` Those four values are the only states a claim can be in, that's enforced in the database.

`00:00:36` Now let me open one of these up so you can see the detail form.

`00:00:44` This screen has a lot more fields, and the diagnosis code is a foreign key into a reference table.

### [00:00:45] f0003
*triggers: change, deixis | also seen at 00:00:47, 00:00:56, 00:00:59*

- **image:** `frames/f0003.png` | **ocr:** `ocr/f0003.txt`
- **ocr:** Appeal Claim

`00:00:56` Watch what happens when I hit appeal, it brings up a modal.

### [00:01:02] f0004
*triggers: change | also seen at 00:01:04, 00:01:05, 00:01:07, 00:01:20*

- **image:** `frames/f0004.png` | **ocr:** `ocr/f0004.txt`
- **ocr:** Claim Dashboard Claims Patients Providers Peports Claims Claim iD Patient Provider Status submited cLM-1001 Nguyen Mercy Pending $41200 2025-08-02 cLM-1002 Bortiz Northgate Approved $1.20450 2025-03-03 cLM-1003, Peyes Mercy Denied $88.20 2025-03-05

`00:01:04` The appeal record belongs to the claim, so it's a one to many relationship there.

`00:01:14` And then we go back to the list, and the status updates.
