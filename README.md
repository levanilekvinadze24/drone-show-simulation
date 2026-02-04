# 🚁 Drone Show Simulation

✨ Illuminated drone swarm simulation using numerical ODE modeling (RK4), PD control,
collision avoidance, and optimal assignment to create synchronized formations
and dynamic tracking.

This project simulates a coordinated swarm of **280 autonomous drones** forming
static shapes, morphing between formations, and tracking a moving object while
maintaining collision-free motion.

---

## 🧠 Core Techniques
- **RK4 time integration** for stable numerical simulation 📐
- **PD control** with velocity saturation ⚙️
- **Inverse-cube repulsion** for collision avoidance 🚧
- **Hungarian algorithm** for optimal drone-to-target assignment 🧮
- **Image & video processing** for shape extraction 🎥

---

## 🧩 Project Structure

### 🔹 Sub-problem 1 — Static Formation
Drones move from a compact square into a handwritten shape extracted from an image.

📸 **Screenshots (Sub-problem 1)**  
<!-- Add two images here -->
<img width="1573" height="705" alt="part1" src="https://github.com/user-attachments/assets/8344509e-0fe8-431f-951f-1e6ed3421c62" />
 <img width="1578" height="710" alt="part11" src="https://github.com/user-attachments/assets/6ccbfb3c-0d7f-499c-8389-2abaac506c50" />



---

### 🔹 Sub-problem 2 — Shape Transition
The swarm smoothly morphs from the handwritten shape into a text greeting
(“HAPPY NEW YEAR!”), preserving spacing and avoiding collisions.

📸 **Screenshot (Sub-problem 2)**  
<!-- Add one image here -->
<img width="1660" height="637" alt="part2" src="https://github.com/user-attachments/assets/46bbf675-cd99-4cd9-9e00-74155e822e0d" />


---

### 🔹 Sub-problem 3 — Dynamic Tracking
Drones form and track the shape of a moving object in video while preserving
formation and adapting to motion in real time.

📸 **Screenshot (Sub-problem 3)**  
<!-- Add one image here -->
<img width="1228" height="737" alt="part3" src="https://github.com/user-attachments/assets/9a0e0e90-3085-4c55-9892-ede4c9bc9662" />


---

## ▶️ How to Run

```bash
# Sub-problem 1
python sub1.py

# Sub-problem 2
python sub2.py

# Sub-problem 3
python sub3.py
