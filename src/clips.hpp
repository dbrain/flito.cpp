// What happens to a clip after the network: is it worth keeping, and how does it begin and end.
#pragma once
#include "motion.hpp"

// How far the liveliest joint gets, compared with the size of the skeleton. The root's own way does not count.
float liveliness(const Animation & a, const Skeleton & s);
float lean(const Animation & a, const Skeleton & s, int frame); // of the trunk from how it stands at rest, in degrees; 0 for what lies or stands on four legs
void finish(Animation & a, const Skeleton & s, Ends ends);

// The words that the network knows for what a player may type: its captions are all like "a person waves".
std::string caption(const std::string & text, bool person);
bool stands_like_a_person(const Skeleton & s, const std::vector<std::string> & labels);
